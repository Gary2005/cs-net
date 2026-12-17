"""把全部选手的胜率曲线画在一起，左右各放一套排名。

左排名：`t = -2.0 s` 的模型胜率（曲线第 0 个点）。
右排名：实际胜率 = 击杀 / (击杀 + 被杀)（曲线末点，也是补在 +15.6 ms 的实际结果）。
中间：每名选手的 129 个模型 tick 均值曲线；颜色只表示角色。

用法::

    python -m experiment.aim_curve.plot_all_players
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any, Optional

import numpy as np

ROLE_COLORS = {
    "sniper": "#E65100",    # 橙红
    "igl": "#7B1FA2",       # 紫（避开蓝绿相近）
    "rifleman": "#2E7D32",  # 绿
}
ROLE_LABELS = {
    "sniper": "狙击手",
    "igl": "指挥 IGL",
    "rifleman": "步枪手",
}
#: 画线顺序：步枪手先画（数量最多），IGL 其次，狙击手最后压在最上面。
DRAW_ORDER = ("rifleman", "igl", "sniper")
ROLE_CN = {"sniper": "狙击手", "igl": "指挥（IGL）", "rifleman": "步枪手"}


def _setup_matplotlib() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans"],
        "axes.unicode_minus": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
    })
    return plt, Patch, PercentFormatter


def load_inputs(
    players_path: Path,
    roles_path: Path,
) -> dict[str, Any]:
    with np.load(players_path) as z:
        names = [str(x) for x in z["names"]]
        t = z["t"].astype(np.float64)
        mean = z["mean"].astype(np.float64)
        kill_share = z["kill_share"].astype(np.float64)
        n_kills = z["n_kills"].astype(np.int64)
        n_deaths = z["n_deaths"].astype(np.int64)

    roles: dict[str, dict[str, str]] = {}
    with roles_path.open(encoding="utf-8-sig", newline="") as fh:
        for row in csv.DictReader(fh):
            roles[row["player"]] = row

    missing = [n for n in names if n not in roles]
    if missing:
        raise ValueError(f"这些选手在 {roles_path} 里没有角色：{missing}")
    role = np.asarray([roles[n]["role"] for n in names], dtype=object)
    team = np.asarray([roles[n]["team"] for n in names], dtype=object)
    if set(role) - set(ROLE_COLORS):
        raise ValueError(f"未知角色：{sorted(set(role) - set(ROLE_COLORS))}")

    return {
        "names": names,
        "t": t,
        "mean": mean,
        "kill_share": kill_share,
        "n_kills": n_kills,
        "n_deaths": n_deaths,
        "role": role,
        "team": team,
    }


def make_rankings(data: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """返回两个排序后的下标数组：左（-2s 胜率降序）、右（实际胜率降序）。"""
    names = np.asarray(data["names"])
    initial = data["mean"][:, 0]
    actual = data["kill_share"]
    # lexsort 最后一个 key 是主键；同值时按昵称排。
    order_left = np.lexsort((names, -initial))
    order_right = np.lexsort((names, -actual))
    return order_left, order_right


def write_rankings_csv(data: dict[str, Any], order_left: np.ndarray, path: Path) -> None:
    initial = data["mean"][:, 0]
    actual = data["kill_share"]
    order_right = np.lexsort((np.asarray(data["names"]), -actual))
    rank_right = {int(i): r + 1 for r, i in enumerate(order_right)}

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=[
            "rank_initial", "player", "role", "role_cn", "team",
            "initial_win_prob", "rank_actual", "actual_win_rate",
            "rank_change", "n_kills", "n_deaths", "n_duels",
        ])
        writer.writeheader()
        for rank, idx in enumerate(order_left, start=1):
            idx = int(idx)
            writer.writerow({
                "rank_initial": rank,
                "player": data["names"][idx],
                "role": data["role"][idx],
                "role_cn": ROLE_CN[data["role"][idx]],
                "team": data["team"][idx],
                "initial_win_prob": f"{initial[idx]:.6f}",
                "rank_actual": rank_right[idx],
                "actual_win_rate": f"{actual[idx]:.6f}",
                "rank_change": rank - rank_right[idx],
                "n_kills": int(data["n_kills"][idx]),
                "n_deaths": int(data["n_deaths"][idx]),
                "n_duels": int(data["n_kills"][idx] + data["n_deaths"][idx]),
            })


def plot(
    data: dict[str, Any],
    order_left: np.ndarray,
    order_right: np.ndarray,
    out_path: Path,
    dpi: int,
    scope: str = "",
) -> None:
    plt, Patch, PercentFormatter = _setup_matplotlib()

    names = data["names"]
    role = data["role"]
    t = data["t"]
    mean = data["mean"]
    actual = data["kill_share"]
    initial = mean[:, 0]
    n = len(names)

    # 80 人时用 28in；人数翻倍时同步加高，保持每行标签的像素高度。
    fig_h = max(28.0, 0.32 * n)
    fig = plt.figure(figsize=(22, fig_h))
    ax_l = fig.add_axes([0.115, 0.055, 0.080, 0.855])
    ax_c = fig.add_axes([0.215, 0.055, 0.570, 0.855])
    ax_r = fig.add_axes([0.805, 0.055, 0.080, 0.855])

    # ── 中间：全部曲线 ──────────────────────────────────────────────
    ax_c.axhline(0.5, color="#718096", lw=0.9, ls=(0, (4, 3)), alpha=0.65, zorder=0)
    for role_name in DRAW_ORDER:
        idxs = [i for i in range(n) if role[i] == role_name]
        alpha = 0.36 if role_name == "rifleman" else 0.62
        lw = 1.00 if role_name == "rifleman" else 1.30
        zorder = {"rifleman": 1, "igl": 2, "sniper": 3}[role_name]
        for i in idxs:
            ax_c.plot(
                t[:-1], mean[i, :-1],
                color=ROLE_COLORS[role_name], alpha=alpha, lw=lw,
                solid_capstyle="round", zorder=zorder,
            )

    # 右端点：实际结果（补点），也是右排名的依据。
    ax_c.scatter(
        np.full(n, t[-1]), actual,
        s=16, c=[ROLE_COLORS[r] for r in role],
        edgecolors="white", linewidths=0.35, alpha=0.9, zorder=6,
    )
    ax_c.axvline(0.0, color="#718096", lw=1.0, ls=":", zorder=0)
    ax_c.axvline(t[-1], color="#A0AEC0", lw=0.8, ls=":", zorder=0)

    ax_c.set_xlim(-2.03, 0.045)
    center_lo = max(
        0.0, math.floor((float(np.min(mean)) - 0.02) * 20) / 20
    )
    center_hi = min(
        1.0, math.ceil((float(np.max(mean)) + 0.02) * 20) / 20
    )
    if center_hi - center_lo < 0.2:
        center_lo, center_hi = 0.35, 0.67
    ax_c.set_ylim(center_lo, center_hi)
    ax_c.set_xticks([-2.0, -1.5, -1.0, -0.5, 0.0])
    ax_c.set_yticks(np.arange(center_lo, center_hi + 1e-9, 0.05))
    ax_c.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_c.set_xlabel(
        "相对击杀时刻（秒）· 0 = 最后活帧 · 右端 = +15.6 ms 的实际结果",
        fontsize=10,
    )
    ax_c.set_ylabel("P(赢下这次对枪)", fontsize=11)
    ax_c.tick_params(colors="#4A5568", labelsize=9)
    ax_c.grid(axis="y", color="#E2E8F0", lw=0.7, alpha=0.9)
    ax_c.set_axisbelow(True)
    for side in ("top", "right"):
        ax_c.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax_c.spines[side].set_color("#CBD5E0")

    ax_c.text(
        0.5, 1.006, f"全部 {n} 条均值曲线（颜色只表示角色，不区分单个选手）",
        transform=ax_c.transAxes, ha="center", va="bottom",
        fontsize=9.5, color="#4A5568",
    )

    # ── 左：-2 s 胜率排名 ──────────────────────────────────────────
    left_vals = initial[order_left]
    x0 = math.floor(left_vals.min() * 100) / 100 - 0.002
    x1 = math.ceil(left_vals.max() * 100) / 100 + 0.002
    y = np.arange(n)

    for k in range(n):
        if k % 2 == 0:
            ax_l.axhspan(k - 0.5, k + 0.5, color="#F7FAFC", zorder=0)

    ax_l.barh(
        y, left_vals - x0, left=x0, height=0.72,
        color=[ROLE_COLORS[role[i]] for i in order_left],
        alpha=0.92, zorder=2,
    )
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(
        [f"{r:>2}  {names[i]}  {initial[i]:.1%}" for r, i in enumerate(order_left, start=1)],
        fontsize=7.0,
    )
    for label, i in zip(ax_l.get_yticklabels(), order_left):
        label.set_color(ROLE_COLORS[role[i]])
    ax_l.set_ylim(n - 0.5, -0.5)
    ax_l.set_xlim(x0, x1)
    ax_l.set_xticks(np.linspace(x0, x1, 3))
    ax_l.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_l.axvline(0.5, color="#718096", lw=0.8, ls=(0, (4, 3)), alpha=0.6, zorder=1)
    ax_l.set_title("前 2 秒胜率排名", fontsize=13, fontweight="bold", pad=12)
    ax_l.tick_params(axis="y", length=0, pad=3)
    ax_l.tick_params(axis="x", labelsize=7, colors="#4A5568")
    ax_l.grid(axis="x", color="#E2E8F0", lw=0.6, alpha=0.9)
    ax_l.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax_l.spines[side].set_visible(False)
    ax_l.spines["bottom"].set_color("#CBD5E0")

    # ── 右：实际胜率排名 ──────────────────────────────────────────
    right_vals = actual[order_right]
    rx0 = math.floor(right_vals.min() * 100) / 100 - 0.002
    rx1 = math.ceil(right_vals.max() * 100) / 100 + 0.002

    for k in range(n):
        if k % 2 == 0:
            ax_r.axhspan(k - 0.5, k + 0.5, color="#F7FAFC", zorder=0)

    ax_r.barh(
        y, right_vals - rx0, left=rx0, height=0.72,
        color=[ROLE_COLORS[role[i]] for i in order_right],
        alpha=0.92, zorder=2,
    )
    ax_r.yaxis.tick_right()
    ax_r.set_yticks(y)
    ax_r.set_yticklabels(
        [f"{r:>2}  {names[i]}  {actual[i]:.1%}" for r, i in enumerate(order_right, start=1)],
        fontsize=7.0,
    )
    for label, i in zip(ax_r.get_yticklabels(), order_right):
        label.set_color(ROLE_COLORS[role[i]])
    ax_r.set_ylim(n - 0.5, -0.5)
    ax_r.set_xlim(rx0, rx1)
    ax_r.set_xticks(np.linspace(rx0, rx1, 3))
    ax_r.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_r.axvline(0.5, color="#718096", lw=0.8, ls=(0, (4, 3)), alpha=0.6, zorder=1)
    ax_r.set_title("实际胜率排名", fontsize=13, fontweight="bold", pad=12)
    ax_r.tick_params(axis="y", length=0, pad=3)
    ax_r.tick_params(axis="x", labelsize=7, colors="#4A5568")
    ax_r.grid(axis="x", color="#E2E8F0", lw=0.6, alpha=0.9)
    ax_r.set_axisbelow(True)
    for side in ("top", "left", "right"):
        ax_r.spines[side].set_visible(False)
    ax_r.spines["bottom"].set_color("#CBD5E0")

    # ── 标题 / 图例 / 脚注 ────────────────────────────────────────
    counts = {r: sum(1 for x in role if x == r) for r in DRAW_ORDER}
    title = f"{n} 名选手 · 对枪胜率曲线与两端排名"
    if scope:
        title += f"（{scope}）"
    fig.text(
        0.5, 0.978,
        title,
        ha="center", va="center", fontsize=25, fontweight="bold", color="#1A202C",
    )
    fig.text(
        0.5, 0.952,
        "左：t = -2.0 s 的模型胜率排名　|　中：全部曲线　|　右：实际击杀占比排名",
        ha="center", va="center", fontsize=12.5, color="#4A5568",
    )
    handles = [
        Patch(facecolor=ROLE_COLORS[r], label=f"{ROLE_LABELS[r]} ({counts[r]})")
        for r in ("sniper", "igl", "rifleman")
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.938),
        ncol=3, frameon=False, fontsize=12, handlelength=1.6,
        columnspacing=3.0,
    )
    fig.text(
        0.5, 0.012,
        "细线：每名选手的均值曲线（129 个模型 tick）　|　"
        "右端圆点：补在 +15.6 ms 的实际结果，右排名按此值排序　|　"
        "颜色只表示角色，不区分单个选手",
        ha="center", va="center", fontsize=9, color="#718096",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def main(argv: Optional[list[str]] = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="python -m experiment.aim_curve.plot_all_players",
        description="全部选手的胜率曲线 + 左右排名（按角色着色）。",
    )
    parser.add_argument("--players", default=str(here / "out" / "players" / "players.npz"))
    parser.add_argument("--roles", default=str(here / "out" / "players" / "players_roles.csv"))
    parser.add_argument("--out", default=str(here / "out" / "players" / "all_players_ranked.png"))
    parser.add_argument("--rankings-out", default=str(here / "out" / "players" / "players_rankings.csv"))
    parser.add_argument("--dpi", type=int, default=170)
    parser.add_argument("--scope", default="", help="标题里的范围标注，如 stage1+2+3")
    args = parser.parse_args(argv)

    data = load_inputs(Path(args.players), Path(args.roles))
    order_left, order_right = make_rankings(data)
    write_rankings_csv(data, order_left, Path(args.rankings_out))

    counts = {r: sum(1 for x in data["role"] if x == r) for r in DRAW_ORDER}
    print(
        f"{len(data['names'])} 名选手 / "
        f"角色 {counts['sniper']} 狙 / {counts['igl']} IGL / {counts['rifleman']} 步枪"
    )
    print("左排名前 5（-2s 胜率）：")
    for rank, i in enumerate(order_left[:5], start=1):
        print(f"  {rank:>2}. {data['names'][i]}  {data['mean'][i, 0]:.1%}")
    print("右排名前 5（实际胜率）：")
    for rank, i in enumerate(order_right[:5], start=1):
        print(f"  {rank:>2}. {data['names'][i]}  {data['kill_share'][i]:.1%}")

    plot(data, order_left, order_right, Path(args.out), args.dpi, scope=args.scope)
    print(f"写入：{args.out}")
    print(f"排名表：{args.rankings_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
