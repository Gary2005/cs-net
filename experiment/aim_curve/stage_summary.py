"""stage1+2+3 的汇总：按 stage / 队伍 / 选手拆开，不把跨 stage 的队伍算重。

输入是合并后的 ``aim_curve.db``（``demos.stage`` / ``kills.stage`` 已写入）与
两套 HLTV 镜像合出来的 ``players_roles.csv``。本脚本只读这两样东西，输出：

    players/players_summary_full.csv    一人一行 + team / role / stage 参与
    players/players_stage_breakdown.csv  选手 × stage 长表
    players/team_stage_breakdown.csv     队伍 × stage 长表
    players/teams_summary.csv            一队一行（多 stage 合并后的真实总量）
    players/stage_summary.csv            每个 stage 的 demo / 回合 / 击杀 / 队伍
    validation.json                      合并口径的硬校验

“一个队打了多个 stage”在汇总口径下只有一个队：

* 同一个 HLTV 队名（按选手归属归一，如 ``The One`` → ``1win``）在全部
  stage 里的击杀/死亡/对枪**合并统计一次**，不按 stage 拆成多支队；
* stage 长表另外保留 ``n_duels_stage1/2/3``，可以清楚看到样本来自哪些阶段；
* 同一份 demo 只属于一个 stage，不跨 stage 重复计；选手也不按 stage 复制。
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from experiment.aim_curve.players import PLAYER_T, build_players

try:  # numpy >= 2.0
    _trapezoid = np.trapezoid
except AttributeError:  # numpy 1.x
    _trapezoid = np.trapz

KEY_TIMES = (-2.0, -1.5, -1.0, -0.5, -0.25, -0.1, 0.0)
KEY_COLUMNS = (
    "p_at_-2s", "p_at_-1.5s", "p_at_-1s", "p_at_-0.5s",
    "p_at_-0.25s", "p_at_-0.1s", "p_at_0s",
)


def stage_key(stage: str) -> tuple[int, str]:
    m = re.search(r"(\d+)", str(stage))
    return (int(m.group(1)) if m else 10 ** 6, str(stage))


def _at(t: np.ndarray, curve: np.ndarray, x: float) -> float:
    return float(curve[int(np.argmin(np.abs(t - x)))])


def _curve_fields(t: np.ndarray, curve: np.ndarray) -> dict[str, Any]:
    """和 ``players_summary.csv`` 同口径的曲线摘要字段。"""
    curve = np.asarray(curve, dtype=np.float64)
    j_min = int(np.argmin(curve[:-1]))
    out: dict[str, Any] = {}
    for name, x in zip(KEY_COLUMNS, KEY_TIMES):
        out[name] = round(_at(t, curve, x), 6)
    out["p_at_death"] = round(float(curve[-1]), 6)
    out["delta_start_death"] = round(float(curve[-1] - curve[0]), 6)
    out["avg_win_prob"] = round(
        float(_trapezoid(curve, t) / (t[-1] - t[0])), 6
    )
    out["min_win_prob"] = round(float(curve[j_min]), 6)
    out["t_min"] = round(float(t[j_min]), 6)
    return out


def _load_roles(path: Path) -> dict[str, dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as fh:
        rows = list(csv.DictReader(fh))
    out = {row["player"]: row for row in rows}
    if len(out) != len(rows):
        raise ValueError("players_roles.csv 里 player 有重复")
    return out


def _subset(data: dict[str, Any], mask: np.ndarray) -> dict[str, Any]:
    """只保留 ``build_players`` 需要的字段，同样顺序。"""
    p_victim = data["p_victim"][mask]
    if p_victim.shape[0] == 0:
        raise ValueError("stage 子集里没有击杀")
    return {
        "p_victim": p_victim,
        "killer": [x for x, keep in zip(data["killer"], mask) if keep],
        "victim": [x for x, keep in zip(data["victim"], mask) if keep],
    }


def _write_csv(path: Path, fields: list[str], rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _roles_for(name: str, roles: dict[str, dict[str, str]]) -> dict[str, str]:
    try:
        return roles[name]
    except KeyError as exc:
        raise ValueError(f"角色表里没有选手 {name!r}") from exc


def _team_rows_from_agg(
    agg: dict[str, Any],
    roles: dict[str, dict[str, str]],
    *,
    require_all: bool = True,
) -> list[dict[str, Any]]:
    """把 ``build_players`` 的结果按 role 表里的 team 汇总成队伍行。"""
    by_team: dict[str, list[int]] = defaultdict(list)
    for i, name in enumerate(agg["names"]):
        team = str(_roles_for(str(name), roles)["team"])
        by_team[team].append(i)

    rows: list[dict[str, Any]] = []
    t = agg["t"]
    for team in sorted(by_team, key=str.casefold):
        idx = by_team[team]
        weights = agg["n_duels"][idx].astype(np.float64)
        mean = np.average(
            agg["mean"][idx].astype(np.float64), axis=0, weights=weights
        )
        nk = int(agg["n_kills"][idx].sum())
        nd = int(agg["n_deaths"][idx].sum())
        n_duels = int(agg["n_duels"][idx].sum())
        if n_duels <= 0:
            continue
        # 以击杀占比为端点：各选手的权重 × 各自端点，数学上等于总队击杀占比。
        kill_share = nk / (nk + nd)
        if abs(float(mean[-1]) - kill_share) > 2e-5:
            raise AssertionError(
                f"{team} 汇总端点 {mean[-1]:.6f} != 击杀占比 {kill_share:.6f}"
            )
        role_count: dict[str, int] = defaultdict(int)
        for i in idx:
            role_count[str(roles[str(agg["names"][i])]["role"])] += 1
        row: dict[str, Any] = {
            "team": team,
            "n_players": len(idx),
            "n_sniper": role_count["sniper"],
            "n_igl": role_count["igl"],
            "n_rifleman": role_count["rifleman"],
            "n_kills": nk,
            "n_deaths": nd,
            "n_duels": n_duels,
            "kill_share": round(kill_share, 6),
        }
        row.update(_curve_fields(t, mean))
        rows.append(row)
    if require_all:
        bad = {r["team"]: r["n_players"] for r in rows if r["n_players"] != 5}
        if bad:
            raise AssertionError(f"这些队伍不是 5 人：{bad}")
    return rows


def _add_ranks(rows: list[dict[str, Any]]) -> None:
    by_initial = sorted(
        range(len(rows)), key=lambda i: (-rows[i]["p_at_-2s"], rows[i]["team"].casefold())
    )
    by_actual = sorted(
        range(len(rows)), key=lambda i: (-rows[i]["kill_share"], rows[i]["team"].casefold())
    )
    for rank, i in enumerate(by_initial, 1):
        rows[i]["rank_initial"] = rank
    for rank, i in enumerate(by_actual, 1):
        rows[i]["rank_actual"] = rank


def make_reports(
    db_path: Path,
    roles_path: Path,
    out_dir: Path,
    summary_json: Path | None = None,
) -> dict[str, Any]:
    from experiment.aim_curve.store import load_curves

    data = load_curves(db_path)
    roles = _load_roles(roles_path)
    stages = sorted(set(data["stage"]), key=stage_key)
    if not stages or any(not s for s in stages):
        raise ValueError("DB 缺少 stage 值：请用多库 --library 运行后的 aim_curve.db")

    names = set(data["killer"]) | set(data["victim"])
    missing_roles = sorted(set(names) - set(roles))
    if missing_roles:
        raise ValueError(f"角色表缺 {len(missing_roles)} 名选手：{missing_roles}")

    # ── 每个 stage 的选手明细（一人一条） ─────────────────────────────────
    stage_aggs: dict[str, dict[str, Any]] = {}
    breakdown: list[dict[str, Any]] = []
    stage_teams: dict[str, set[str]] = {}
    for stage in stages:
        mask = np.asarray([s == stage for s in data["stage"]], dtype=bool)
        sub = _subset(data, mask)
        agg = build_players(sub)
        stage_aggs[stage] = agg
        stage_teams[stage] = set()
        for i, name in enumerate(agg["names"]):
            role_row = _roles_for(str(name), roles)
            team = role_row["team"]
            stage_teams[stage].add(str(team))
            row = {
                "stage": stage,
                "team": team,
                "role": role_row["role"],
                "player": str(name),
                "n_kills": int(agg["n_kills"][i]),
                "n_deaths": int(agg["n_deaths"][i]),
                "n_duels": int(agg["n_duels"][i]),
                "kill_share": round(float(agg["kill_share"][i]), 6),
            }
            row.update(_curve_fields(agg["t"], agg["mean"][i]))
            breakdown.append(row)

    breakdown.sort(
        key=lambda r: (stage_key(r["stage"]), str(r["team"]).casefold(),
                       str(r["player"]).casefold())
    )
    breakdown_fields = [
        "stage", "team", "role", "player", "n_kills", "n_deaths", "n_duels",
        "kill_share", *KEY_COLUMNS, "p_at_death", "delta_start_death",
        "avg_win_prob", "min_win_prob", "t_min",
    ]
    _write_csv(out_dir / "players_stage_breakdown.csv", breakdown_fields, breakdown)

    # ── 队伍：整体（跨 stage 合并）+ 分 stage ─────────────────────────────
    overall = build_players(data)
    team_rows = _team_rows_from_agg(overall, roles)
    _add_ranks(team_rows)

    # 多 stage 参与信息来自 stage 长表（真实样本量），不是按 demo 猜的。
    duels_by_team_stage: dict[tuple[str, str], int] = {}
    for r in breakdown:
        key = (str(r["team"]), str(r["stage"]))
        duels_by_team_stage[key] = duels_by_team_stage.get(key, 0) + int(r["n_duels"])
    for row in team_rows:
        team = str(row["team"])
        played = [s for s in stages if (team, s) in duels_by_team_stage]
        row["n_stages"] = len(played)
        row["stages"] = " -> ".join(played)
        for s in stages:
            row[f"n_duels_{s}"] = int(duels_by_team_stage.get((team, s), 0))
    team_fields = [
        "rank_initial", "team", "n_stages", "stages", "n_players",
        "n_sniper", "n_igl", "n_rifleman", "n_kills", "n_deaths", "n_duels",
        "kill_share", *KEY_COLUMNS, "p_at_death", "delta_start_death",
        "avg_win_prob", "min_win_prob", "t_min", "rank_actual",
    ] + [f"n_duels_{s}" for s in stages]
    _write_csv(out_dir / "teams_summary.csv", team_fields, team_rows)

    team_stage_rows: list[dict[str, Any]] = []
    for stage in stages:
        sta = stage_aggs[stage]
        for row in _team_rows_from_agg(sta, roles):
            row2 = {"stage": stage, **row}
            team_stage_rows.append(row2)
    team_stage_rows.sort(key=lambda r: (stage_key(r["stage"]), str(r["team"]).casefold()))
    team_stage_fields = [
        "stage", "team", "n_players", "n_sniper", "n_igl", "n_rifleman",
        "n_kills", "n_deaths", "n_duels", "kill_share", *KEY_COLUMNS,
        "p_at_death", "delta_start_death", "avg_win_prob", "min_win_prob", "t_min",
    ]
    _write_csv(out_dir / "team_stage_breakdown.csv", team_stage_fields, team_stage_rows)

    # ── 选手总表 + stage 参与信息（一人一行） ────────────────────────────
    p_rows: list[dict[str, Any]] = []
    for i, name in enumerate(overall["names"]):
        role_row = _roles_for(str(name), roles)
        row: dict[str, Any] = {
            "player": str(name),
            "team": role_row["team"],
            "role": role_row["role"],
            "n_kills": int(overall["n_kills"][i]),
            "n_deaths": int(overall["n_deaths"][i]),
            "n_duels": int(overall["n_duels"][i]),
            "kill_share": round(float(overall["kill_share"][i]), 6),
        }
        row.update(_curve_fields(overall["t"], overall["mean"][i]))
        mine = [r for r in breakdown if r["player"] == str(name)]
        row["n_stages"] = len(mine)
        row["stages"] = " -> ".join(r["stage"] for r in mine)
        for s in stages:
            sub = [r for r in mine if r["stage"] == s]
            row[f"n_duels_{s}"] = int(sub[0]["n_duels"]) if sub else 0
        p_rows.append(row)
    p_rows.sort(key=lambda r: (str(r["team"]).casefold(), str(r["player"]).casefold()))
    p_fields = [
        "player", "team", "role", "n_stages", "stages", "n_kills", "n_deaths",
        "n_duels", "kill_share", *KEY_COLUMNS, "p_at_death", "delta_start_death",
        "avg_win_prob", "min_win_prob", "t_min",
    ] + [f"n_duels_{s}" for s in stages]
    _write_csv(out_dir / "players_summary_full.csv", p_fields, p_rows)

    # ── stage 概况 ─────────────────────────────────────────────────────────
    db_summary = json.loads(summary_json.read_text(encoding="utf-8")) \
        if summary_json and summary_json.exists() else {}
    by_stage = db_summary.get("by_stage") or {}
    stage_rows: list[dict[str, Any]] = []
    for stage in stages:
        b = by_stage.get(stage, {})
        aa = stage_aggs[stage]
        role_counts = defaultdict(int)
        for name in aa["names"]:
            role_counts[str(roles[str(name)]["role"])] += 1
        stage_rows.append({
            "stage": stage,
            "demos": b.get("demos"),
            "rounds": b.get("rounds"),
            "kills": b.get("kills"),
            "skips": b.get("skips"),
            "early_kills": b.get("early_kills"),
            "n_teams": len(stage_teams[stage]),
            "n_players": len(aa["names"]),
            "n_sniper": role_counts["sniper"],
            "n_igl": role_counts["igl"],
            "n_rifleman": role_counts["rifleman"],
            "team_list": "; ".join(sorted(stage_teams[stage], key=str.casefold)),
        })
    _write_csv(
        out_dir / "stage_summary.csv",
        ["stage", "demos", "rounds", "kills", "skips", "early_kills",
         "n_teams", "n_players", "n_sniper", "n_igl", "n_rifleman", "team_list"],
        stage_rows,
    )

    # ── 硬校验：demo 不重复、kill key 不重复、每队 5 人、角色全匹配 ──────
    conn = sqlite3.connect(str(db_path))
    try:
        n_demos = conn.execute("SELECT COUNT(*) FROM demos").fetchone()[0]
        n_demo_distinct = conn.execute(
            "SELECT COUNT(DISTINCT demo) FROM demos"
        ).fetchone()[0]
        n_kills_rows = conn.execute("SELECT COUNT(*) FROM kills").fetchone()[0]
        n_kill_keys = conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT demo, round_idx, kill_tick, "
            "killer_slot, victim_slot FROM kills)"
        ).fetchone()[0]
        demo_stage_mix = conn.execute(
            "SELECT COUNT(*) FROM (SELECT demo FROM kills GROUP BY demo "
            "HAVING COUNT(DISTINCT stage) > 1)"
        ).fetchone()[0]
        bad_kills_stage = conn.execute(
            "SELECT COUNT(*) FROM kills k JOIN demos d ON d.demo=k.demo "
            "WHERE k.stage != d.stage"
        ).fetchone()[0]
        n_stage_links = conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT demo, stage FROM kills)"
        ).fetchone()[0]
        n_demo_stage_links = conn.execute(
            "SELECT COUNT(*) FROM (SELECT DISTINCT demo, stage FROM demos)"
        ).fetchone()[0]
    finally:
        conn.close()
    team_sizes = {
        str(r["team"]): int(r["n_players"]) for r in team_rows
    }
    checks = {
        "demos": int(n_demos),
        "unique_demo_names": int(n_demo_distinct),
        "duplicate_demos": int(n_demos - n_demo_distinct),
        "kills": int(n_kills_rows),
        "unique_kill_keys": int(n_kill_keys),
        "duplicate_kill_keys": int(n_kills_rows - n_kill_keys),
        "demos_with_multiple_stages": int(demo_stage_mix),
        "kills_with_wrong_stage": int(bad_kills_stage),
        "stage_links_kills": int(n_stage_links),
        "stage_links_demos": int(n_demo_stage_links),
        "stage_links_match": bool(n_stage_links == n_demo_stage_links),
        "teams": len(team_sizes),
        "players": len(names),
        "non_five_player_teams": {k: v for k, v in team_sizes.items() if v != 5},
        "players_missing_roles": missing_roles,
        "stage_teams": {s: len(v) for s, v in stage_teams.items()},
        "multi_stage_teams": [
            {"team": r["team"], "n_stages": r["n_stages"], "stages": r["stages"],
             "n_duels": r["n_duels"]}
            for r in team_rows if int(r["n_stages"]) > 1
        ],
    }
    if checks["duplicate_demos"] or checks["duplicate_kill_keys"] \
            or checks["demos_with_multiple_stages"] or checks["kills_with_wrong_stage"] \
            or checks["stage_links_match"] is not True \
            or checks["non_five_player_teams"] or checks["players_missing_roles"]:
        raise AssertionError(f"合并校验失败：{json.dumps(checks, ensure_ascii=False)}")
    (out_dir.parent / "validation.json").write_text(
        json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    if db_summary:
        db_summary["scope"] = "stage1+stage2+stage3" if stages == [
            "stage1", "stage2", "stage3"
        ] else " + ".join(stages)
        db_summary["unique_players"] = len(names)
        db_summary["unique_teams"] = len(team_sizes)
        db_summary["stage_teams"] = {s: len(v) for s, v in stage_teams.items()}
        db_summary["multi_stage_teams"] = checks["multi_stage_teams"]
        db_summary["validation"] = {
            k: checks[k] for k in (
                "demos", "unique_demo_names", "duplicate_demos", "kills",
                "unique_kill_keys", "duplicate_kill_keys",
                "demos_with_multiple_stages", "kills_with_wrong_stage",
                "stage_links_match", "teams", "players",
                "non_five_player_teams", "players_missing_roles",
            )
        }
        (out_dir.parent / "summary.json").write_text(
            json.dumps(db_summary, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    print(f"stage: {', '.join(stages)}")
    print(f"选手 {len(names)} 人 / 队伍 {len(team_sizes)} 支 / "
          f"多 stage 队伍 {len(checks['multi_stage_teams'])} 支")
    for r in team_rows:
        if int(r["n_stages"]) > 1:
            print(f"  {r['team']}: {r['stages']}  duel={r['n_duels']}")
    print(f"写入：{out_dir}")
    return checks


def main(argv: list[str] | None = None) -> int:
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(
        prog="python -m experiment.aim_curve.stage_summary",
        description="stage1+2+3 的选手 / 队伍 / stage 汇总与去重校验",
    )
    parser.add_argument("--db", default=str(here / "out_all" / "aim_curve.db"))
    parser.add_argument("--roles", default=str(here / "out_all" / "players" / "players_roles.csv"))
    parser.add_argument("--out", default=str(here / "out_all" / "players"))
    parser.add_argument("--summary", default=str(here / "out_all" / "summary.json"))
    args = parser.parse_args(argv)
    out_dir = Path(args.out)
    make_reports(
        Path(args.db), Path(args.roles), out_dir,
        summary_json=Path(args.summary),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
