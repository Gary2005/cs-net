"""每支队伍一张图：5 名选手的胜率曲线 + 左右排名。

版式和总览图一致：
    左：t = -2.0 s 的模型胜率排名
    中：5 条均值曲线
    右：实际胜率（击杀占比）排名
颜色：橙 = 狙击手，紫 = IGL，绿 = 步枪手。

用法::

    python -m experiment.aim_curve.plot_teams
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Any, Optional

import numpy as np

from experiment.aim_curve.plot_all_players import (
    DRAW_ORDER,
    ROLE_COLORS,
    ROLE_CN,
    ROLE_LABELS,
    _setup_matplotlib,
    load_inputs,
)


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", text).strip("_") or "team"


def _axis_limits(values: np.ndarray, min_span: float = 0.02) -> tuple[float, float]:
    lo = float(values.min()) - 0.003
    hi = float(values.max()) + 0.003
    if hi - lo < min_span:
        mid = (lo + hi) / 2
        lo, hi = mid - min_span / 2, mid + min_span / 2
    return lo, hi


def plot_team(
    plt: Any,
    Patch: Any,
    PercentFormatter: Any,
    data: dict[str, Any],
    idxs: list[int],
    out_path: Path,
    dpi: int,
    stage_text: str = "",
) -> None:
    names = data["names"]
    role = data["role"]
    t = data["t"]
    mean = data["mean"]
    actual = data["kill_share"]
    initial = mean[:, 0]

    team = data["team"][idxs[0]]
    k = len(idxs)
    order_left = sorted(idxs, key=lambda i: (-initial[i], names[i].casefold()))
    order_right = sorted(idxs, key=lambda i: (-actual[i], names[i].casefold()))

    fig = plt.figure(figsize=(16, 9))
    ax_l = fig.add_axes([0.140, 0.145, 0.095, 0.675])
    ax_c = fig.add_axes([0.255, 0.145, 0.490, 0.675])
    ax_r = fig.add_axes([0.760, 0.145, 0.095, 0.675])

    # ── 中间：5 条曲线 ────────────────────────────────────────────
    for role_name in DRAW_ORDER:
        for i in idxs:
            if role[i] != role_name:
                continue
            ax_c.plot(
                t[:-1], mean[i, :-1],
                color=ROLE_COLORS[role_name], alpha=0.88, lw=2.3,
                solid_capstyle="round", zorder={"rifleman": 1, "igl": 2, "sniper": 3}[role_name],
            )
    ax_c.scatter(
        np.full(k, t[-1]), actual[idxs],
        s=65, c=[ROLE_COLORS[role[i]] for i in idxs],
        edgecolors="white", linewidths=0.6, zorder=6,
    )
    ax_c.axvline(0.0, color="#718096", lw=1.0, ls=":", zorder=0)
    ax_c.axvline(t[-1], color="#A0AEC0", lw=0.8, ls=":", zorder=0)

    vals = np.concatenate([mean[idxs, :-1].ravel(), actual[idxs]])
    lo, hi = float(vals.min()) - 0.008, float(vals.max()) + 0.008
    if hi - lo < 0.06:
        mid = (lo + hi) / 2
        lo, hi = mid - 0.03, mid + 0.03
    if lo < 0.5 < hi:
        ax_c.axhline(0.5, color="#718096", lw=0.9, ls=(0, (4, 3)), alpha=0.65, zorder=0)
    ax_c.set_ylim(lo, hi)
    ax_c.set_xlim(-2.03, 0.045)
    ax_c.set_xticks([-2.0, -1.5, -1.0, -0.5, 0.0])
    ax_c.set_yticks(np.linspace(lo, hi, 4))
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

    # ── 左：-2 s 胜率排名 ──────────────────────────────────────────
    y = np.arange(k)
    lv = np.asarray([initial[i] for i in order_left])
    lx0, lx1 = _axis_limits(lv)
    for row in range(k):
        if row % 2 == 0:
            ax_l.axhspan(row - 0.5, row + 0.5, color="#F7FAFC", zorder=0)
    ax_l.barh(
        y, lv - lx0, left=lx0, height=0.55,
        color=[ROLE_COLORS[role[i]] for i in order_left], alpha=0.92, zorder=2,
    )
    ax_l.set_yticks(y)
    ax_l.set_yticklabels(
        [f"{r}  {names[i]}  {initial[i]:.1%}" for r, i in enumerate(order_left, start=1)],
        fontsize=10.5,
    )
    for label, i in zip(ax_l.get_yticklabels(), order_left):
        label.set_color(ROLE_COLORS[role[i]])
    ax_l.set_ylim(k - 0.5, -0.5)
    ax_l.set_xlim(lx0, lx1)
    ax_l.set_xticks(np.linspace(lx0, lx1, 3))
    ax_l.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_l.axvline(0.5, color="#718096", lw=0.8, ls=(0, (4, 3)), alpha=0.6, zorder=1)
    ax_l.set_title("前 2 秒胜率排名", fontsize=12.5, fontweight="bold", pad=10)
    ax_l.tick_params(axis="y", length=0, pad=3)
    ax_l.tick_params(axis="x", labelsize=7.5, colors="#4A5568")
    ax_l.grid(axis="x", color="#E2E8F0", lw=0.6, alpha=0.9)
    ax_l.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax_l.spines[side].set_visible(False)
    ax_l.spines["bottom"].set_color("#CBD5E0")

    # ── 右：实际胜率排名 ──────────────────────────────────────────
    rv = np.asarray([actual[i] for i in order_right])
    rx0, rx1 = _axis_limits(rv)
    for row in range(k):
        if row % 2 == 0:
            ax_r.axhspan(row - 0.5, row + 0.5, color="#F7FAFC", zorder=0)
    ax_r.barh(
        y, rv - rx0, left=rx0, height=0.55,
        color=[ROLE_COLORS[role[i]] for i in order_right], alpha=0.92, zorder=2,
    )
    ax_r.yaxis.tick_right()
    ax_r.set_yticks(y)
    ax_r.set_yticklabels(
        [f"{r}  {names[i]}  {actual[i]:.1%}" for r, i in enumerate(order_right, start=1)],
        fontsize=10.5,
    )
    for label, i in zip(ax_r.get_yticklabels(), order_right):
        label.set_color(ROLE_COLORS[role[i]])
    ax_r.set_ylim(k - 0.5, -0.5)
    ax_r.set_xlim(rx0, rx1)
    ax_r.set_xticks(np.linspace(rx0, rx1, 3))
    ax_r.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    ax_r.axvline(0.5, color="#718096", lw=0.8, ls=(0, (4, 3)), alpha=0.6, zorder=1)
    ax_r.set_title("实际胜率排名", fontsize=12.5, fontweight="bold", pad=10)
    ax_r.tick_params(axis="y", length=0, pad=3)
    ax_r.tick_params(axis="x", labelsize=7.5, colors="#4A5568")
    ax_r.grid(axis="x", color="#E2E8F0", lw=0.6, alpha=0.9)
    ax_r.set_axisbelow(True)
    for side in ("top", "left", "right"):
        ax_r.spines[side].set_visible(False)
    ax_r.spines["bottom"].set_color("#CBD5E0")

    # ── 标题 / 图例 / 脚注 ────────────────────────────────────────
    counts = {r: sum(1 for i in idxs if role[i] == r) for r in DRAW_ORDER}
    fig.text(
        0.5, 0.955,
        f"{team} · 5 名选手的对枪胜率曲线",
        ha="center", va="center", fontsize=22, fontweight="bold", color="#1A202C",
    )
    subtitle = "左：t = -2.0 s 的模型胜率排名　|　中：5 条曲线　|　右：实际击杀占比排名"
    if stage_text:
        subtitle += f"　|　stage：{stage_text}"
    fig.text(
        0.5, 0.905,
        subtitle,
        ha="center", va="center", fontsize=11.5, color="#4A5568",
    )
    handles = [
        Patch(facecolor=ROLE_COLORS[r], label=f"{ROLE_LABELS[r]} ({counts[r]})")
        for r in ("sniper", "igl", "rifleman")
        if counts[r]
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.865),
        ncol=len(handles), frameon=False, fontsize=10.5,
        handlelength=1.5, columnspacing=2.5,
    )
    fig.text(
        0.5, 0.028,
        "曲线：5 名选手的均值曲线（129 个模型 tick）　|　"
        "右端圆点：补在 +15.6 ms 的实际结果，右排名按此值排序　|　"
        "颜色只表示角色",
        ha="center", va="center", fontsize=8.5, color="#718096",
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, facecolor="white")
    plt.close(fig)


def write_readme(
    data: dict[str, Any],
    teams: dict[str, list[int]],
    out_dir: Path,
    stage_info: Optional[dict[str, str]] = None,
) -> None:
    lines = [
        "# 队伍分图",
        "",
        "每队一张，版式和总览图一致：",
        "",
        "- 左：`t = -2.0 s` 的模型胜率排名",
        "- 中：5 名选手的均值曲线",
        "- 右：实际胜率（击杀 / (击杀 + 被杀)）排名",
        "",
        "橙 = 狙击手，紫 = IGL，绿 = 步枪手。",
        "",
        "| 队伍 | 图 | 狙击手 | IGL | 步枪手 | stage |",
        "|---|---|---|---|---|---|",
    ]
    for team in sorted(teams, key=str.casefold):
        idxs = teams[team]
        by_role = {
            r: sorted(
                (data["names"][i] for i in idxs if data["role"][i] == r),
                key=str.casefold,
            )
            for r in ("sniper", "igl", "rifleman")
        }
        lines.append(
            f"| {team} | [{_slug(team)}.png]({_slug(team)}.png) | "
            f"{', '.join(by_role['sniper'])} | "
            f"{', '.join(by_role['igl'])} | "
            f"{', '.join(by_role['rifleman'])} | "
            f"{(stage_info or {}).get(team, '')} |"
        )
    lines += [
        "",
        "由 `python -m experiment.aim_curve.plot_teams` 生成。",
    ]
    (out_dir / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv: Optional[list[str]] = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="python -m experiment.aim_curve.plot_teams",
        description="每支队伍一张：5 条曲线 + 左右排名。",
    )
    parser.add_argument("--players", default=str(here / "out" / "players" / "players.npz"))
    parser.add_argument("--roles", default=str(here / "out" / "players" / "players_roles.csv"))
    parser.add_argument("--out-dir", default=str(here / "out" / "players" / "teams"))
    parser.add_argument("--dpi", type=int, default=180)
    parser.add_argument("--team", help="只画一支队伍（名字精确匹配）")
    parser.add_argument(
        "--stages-csv",
        help="teams_summary.csv（默认找 players.npz 同目录的 teams_summary.csv）",
    )
    args = parser.parse_args(argv)

    data = load_inputs(Path(args.players), Path(args.roles))
    stage_info: Optional[dict[str, str]] = None
    stages_csv = Path(args.stages_csv) if args.stages_csv else \
        Path(args.players).parent / "teams_summary.csv"
    if stages_csv.exists():
        import csv

        with stages_csv.open(encoding="utf-8-sig", newline="") as fh:
            stage_info = {
                row["team"]: row.get("stages", "")
                for row in csv.DictReader(fh)
            }
    teams: dict[str, list[int]] = {}
    for i, team in enumerate(data["team"]):
        teams.setdefault(str(team), []).append(i)

    bad = {t: len(v) for t, v in teams.items() if len(v) != 5}
    if bad:
        raise ValueError(f"这些队伍不是 5 人：{bad}")

    if args.team:
        if args.team not in teams:
            raise ValueError(f"找不到队伍 {args.team!r}；可选：{sorted(teams)}")
        teams = {args.team: teams[args.team]}

    plt, Patch, PercentFormatter = _setup_matplotlib()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if not args.team:
        for old in out_dir.glob("*.png"):
            old.unlink()

    for team in sorted(teams, key=str.casefold):
        idxs = teams[team]
        out_path = out_dir / f"{_slug(team)}.png"
        plot_team(
            plt, Patch, PercentFormatter, data, idxs, out_path, args.dpi,
            stage_text=(stage_info or {}).get(team, ""),
        )
        print(f"{team}: {out_path.name}")

    if not args.team:
        write_readme(data, teams, out_dir, stage_info=stage_info)
    print(f"完成：{len(teams)} 张 -> {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
