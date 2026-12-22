#!/usr/bin/env python3
"""AI 数据统计（`app/ai/stats.py` + `/api/ai/stats` + 玩家页的两个统计端点）。

这里能抓到、而且**不会报错**的错有三类：

  1. **时间轴错位**。`build_round_stats` 要"击杀前一个 / 后一个采样点"，而
     `predict_round` 手里的 `samples` 是**采样下标**（0, 16, 32…）、回合事件里的
     `t` 是 **tick**（9808, 9824…）。把两者当同一个轴用不会抛异常：每一次击杀
     都会落到"最后一个采样点之后"，影响力全变成 ±0.002 那种假数字。
     所以下面用手算的用例把精确值钉死。
  2. **加减反了**。击杀的影响力是"后减前"（按击杀者那一队），死者拿到的必须是
     同一个 Δ 的反号。符号反了界面上看着一样"有正有负"，只有手算能发现。
  3. **聚合口径**。跨场 / 跨回合要"先把累计量相加、再除一次"，不是平均值的
     平均（否则 5 回合的一场会和 24 回合的一场一样重）。

    python app/tests/test_ai_stats.py
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_ROOT), str(_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import numpy as np  # noqa: E402

from app.ai import stats as st  # noqa: E402

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

PASSED = 0
FAILED: list[str] = []


def _with_p(probes: list[dict], values: list[float]) -> list[dict]:
    """给探针塞上 `p = P(受害者赢)`。

    新口径一枪只问一个方向（模型的 `antisym` 让两个方向精确互补），概率由
    `service.predict_round` 从对枪窗口的第 65 列读出来塞进 `p`，这里直接模拟。
    """
    for q, p in zip(probes, values):
        q["p"] = float(p)
    return probes


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED
    if cond:
        PASSED += 1
        print(f"  ok   {name}")
    else:
        FAILED.append(name)
        print(f"  FAIL {name}   {detail}" if detail else f"  FAIL {name}")


def close(a, b, tol=1e-6) -> bool:
    return a is not None and abs(float(a) - float(b)) <= tol


# ═══════════════════════════════════════════════════════════════════════════
# 合成用例：8 个采样点、10 个人、2 次击杀（其中一次是回合结束那一枪）
# ═══════════════════════════════════════════════════════════════════════════
#
#   ticks   0    16   32   48   64   80   96   112      (113 = 采样范围外那一枪)
#   win_ct  .5   .5   .5   .8   .8   .8   .9   0.2      (模型看错，T 最终赢)
#
#   击杀 1：t=48 玩家 0(CT) 杀 5(T)
#       击杀者：win_ct[32]=.5 → win_ct[48]=.8     → +0.30
#       受害者：1-.5=.5 → 1-.8=.2                 → -0.30
#   击杀 2：t=113（> ticks[-1]）玩家 5(T) 杀 1(CT)
#       击杀者：后一个采样点不存在 → 按回合胜负补（T 赢 → 1.0）；
#               前一个点 win_T[112] = 1-0.2 = 0.8  → +0.20
#       受害者：前一个点 win_CT[112] = 0.2，后一个点按胜负补 0.0 → -0.20
#
#   击杀影响力 / 死亡影响力：一次对枪只算一个 Δ，两个人反号
#       击杀 1：win_CT[32]=.5 → win_CT[48]=.8                    Δ=+0.30
#               玩家 0（CT，击杀者）+0.30；玩家 5（T，死者）-0.30
#       击杀 2：t=113（> ticks[-1]）→ 后一个点按胜负补（T 赢 → 1.0）；
#               前一个点 win_T[112] = 1-0.2 = 0.8               Δ=+0.20
#               玩家 5（T，击杀者）+0.20；玩家 1（CT，死者）-0.20
#
#   回合影响力 = 按每次死亡把 d 分给死者 −d、对手按原始伤害占比 +d
#       击杀 1：d=.30，玩家 5 受到对手 0 的 30 + 对手 2 的 90 = 120（>100）；
#               队友 6 的 80 与自伤 10 不算
#               玩家 0：+.075，玩家 2：+.225，玩家 5：-.30
#       击杀 2：d=.20，玩家 1 受到对手 5 的 20 + 对手 6 的 30 + 对手 7 的 50 = 100；
#               队友 3 的 40 不算；阵亡后 t=120 的 100 也不算
#               玩家 5：+.04，玩家 6：+.06，玩家 7：+.10，玩家 1：-.20
#       合计：玩家 0 +.075，玩家 1 -.20，玩家 2 +.225，玩家 5 -.26，
#             玩家 6 +.06，玩家 7 +.10，其余人 0；十个人加起来 = 0
#       平均击杀影响力仍是旧口径：玩家 0 .30，玩家 5 .20
#
#   next_death[t][0] 全是 0.1；next_kill[t][0] 全是 0.3
#   玩家 3 在第 5 个采样点（tick 64）之后死了 → 他只有 4 个"活着的采样点"
#
#   对枪评分：`p` = P(受害者赢)，一枪一个方向（antisym 保证 P(击杀者赢) = 1 - p）
#       击杀 1：p=0.10（P(击杀者赢)=0.90）   击杀 2：p=0.75（P(击杀者赢)=0.25）
#       玩家 0：+0.10                   （1 次，击杀 1 的击杀者）
#       玩家 5：-0.10 + 0.75 = +0.65    （2 次，击杀 1 的受害者 + 击杀 2 的击杀者）
#       玩家 1：-0.75                   （1 次，击杀 2 的受害者）


def fixture():
    ticks = np.array([0, 16, 32, 48, 64, 80, 96, 112], dtype=np.int64)
    secs = ticks.astype(np.float64) / 64.0
    frames = ticks.size
    alive = np.ones((frames, 10), dtype=bool)
    alive[4:, 3] = False                      # 玩家 3 从 tick 64 起是死的
    team = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1, 1], dtype=np.int8)

    tensors = SimpleNamespace(ticks=ticks, seconds=secs, alive=alive, team=team)

    win_ct = np.array([0.5, 0.5, 0.5, 0.8, 0.8, 0.8, 0.9, 0.2])
    nd = np.zeros((frames, 11), dtype=np.float64)
    nk = np.zeros((frames, 11), dtype=np.float64)
    nd[:, 0] = 0.1
    nk[:, 0] = 0.3
    spatial = {"win": win_ct, "next_death": nd, "next_kill": nk}

    rnd = {
        "ticks": ticks.tolist(),
        "round_seconds": secs.tolist(),
        "winner": "T",
        "teams": ["CT"] * 5 + ["T"] * 5,
        "players": [{"x": [0.0] * frames, "y": [0.0] * frames,
                     "alive": alive[:, p].tolist()} for p in range(10)],
        "events": {"kills": [
            {"t": 48, "a": 0, "v": 5, "w": 1, "hs": False, "dmg": 100},
            {"t": 113, "a": 5, "v": 1, "w": 1, "hs": False, "dmg": 100},
            {"t": 48, "a": 2, "v": 2, "w": 1},          # 自杀：不算
            {"t": 48, "a": 0, "v": 1, "w": 1},          # 队友击杀：不算
        ], "damage": [
            # 击杀 1 的受害者 5：对手 0 和 2 的原始伤害合计 120（不截断 100）。
            {"t": 30, "a": 0, "v": 5, "hp": 30, "w": 1},
            {"t": 40, "a": 2, "v": 5, "hp": 90, "w": 1},
            # 队友伤害 / 自伤不能进 x。
            {"t": 35, "a": 6, "v": 5, "hp": 80, "w": 1},
            {"t": 40, "a": 5, "v": 5, "hp": 10, "w": 1},
            # 击杀 2 的受害者 1：三个对手分别打了 20 / 30 / 50，合计 100。
            {"t": 70, "a": 5, "v": 1, "hp": 20, "w": 1},
            {"t": 80, "a": 6, "v": 1, "hp": 30, "w": 1},
            {"t": 90, "a": 7, "v": 1, "hp": 50, "w": 1},
            # 队友伤害不算。
            {"t": 100, "a": 3, "v": 1, "hp": 40, "w": 1},
            # 玩家 1 已经在 t=113 阵亡，阵亡后的伤害不能再参与这一死亡。
            {"t": 120, "a": 8, "v": 1, "hp": 100, "w": 1},
        ]},
    }
    return tensors, rnd, spatial


def test_probes() -> None:
    print("\n击杀探针（击杀前 2 秒的采样点）")
    tensors, rnd, _ = fixture()
    probes = st.kill_probes(tensors, rnd)
    check("只认两场对枪（自杀 / 队友击杀被滤掉）", len(probes) == 2, str(probes))
    check("第一场是 (0 杀 5) @ t=48", probes[0]["a"] == 0 and probes[0]["v"] == 5
          and probes[0]["t"] == 48, str(probes[0]))
    check("第二场是回合结束那一枪 (5 杀 1) @ t=113",
          probes[1]["a"] == 5 and probes[1]["v"] == 1 and probes[1]["t"] == 113,
          str(probes[1]))
    check("探针落在「击杀前 2 秒」的采样点上（0.75 - 2 = 负数 → 夹到 0）",
          all(p["i"] == 0 for p in probes), str([p["i"] for p in probes]))
    check("探针带上回合内秒数（t=48 → 0.75 s）",
          close(probes[0]["sec"], 0.75), str(probes[0].get("sec")))
    check("回合结束那一枪的秒数 = 最后一帧 + 1 tick",
          close(probes[1]["sec"], round(113 / 64.0, 3)), str(probes[1].get("sec")))

    # 击杀在回合中段：t=96 → 1.5 - 2 = -0.5 还是负数，所以再造一个靠后的
    ticks = np.arange(0, 64 * 5, 16, dtype=np.int64)
    tensors2 = SimpleNamespace(ticks=ticks,
                               seconds=ticks.astype(np.float64) / 64.0,
                               alive=np.ones((ticks.size, 10), bool),
                               team=np.array([0] * 5 + [1] * 5, np.int8))
    # 最后一帧是 304（下标 19），后退 8 个采样点 = 128 tick = 2 秒 → t = 176，
    # 探针再往前 2 秒 = 112 tick… 不，176-128=48 tick 不在采样点上，所以落到
    # 48 之前最近的一格？—— 见断言：tick 176 对应 2.75 s，减 2 s = 0.75 s，
    # 也就是第 3 个采样点（0、16、32、48 → 0.75 s 正好是 48）。
    rnd2 = {"ticks": ticks.tolist(), "winner": "CT",
            "teams": ["CT"] * 5 + ["T"] * 5,
            "events": {"kills": [{"t": 176, "a": 0, "v": 5}]}}
    probe = st.kill_probes(tensors2, rnd2)[0]
    check("击杀在 t=176（2.75 s）时，探针取「前 2 秒」= 0.75 s 那一格",
          probe["i"] == 3, str(probe))


def test_round_kills_payload() -> None:
    print("\n逐击杀记录（回放页「本回合击杀」）")
    tensors, rnd, spatial = fixture()
    probes = st.kill_probes(tensors, rnd)
    _with_p(probes, [0.1, 0.75])
    out = st.build_round_stats(tensors, rnd, np.arange(tensors.ticks.size),
                               spatial, probes)
    kills = st.round_kills_payload(probes, out["kill_contributions"])
    check("一枪一条（自杀 / 队友击杀在 duel_kills 就滤掉了）", len(kills) == 2,
          str(kills))
    check("击杀者 / 受害者 / tick 原样带出去",
          kills[0]["a"] == 0 and kills[0]["v"] == 5 and kills[0]["t"] == 48,
          str(kills[0]))
    check("p = P(受害者赢)，和对枪评分读的是同一列",
          close(kills[0]["p"], 0.1), str(kills[0]))
    check("p_kill = 1 - p（击杀概率）",
          close(kills[0]["p_kill"], 0.9), str(kills[0]))
    check("sec 是回合内秒数", close(kills[0]["sec"], 0.75), str(kills[0]))

    def by_idx(row):
        return {int(c["idx"]): c for c in row["contributions"]}

    k1, k2 = kills
    k1c, k2c = by_idx(k1), by_idx(k2)
    check("击杀 1：d=.30，对手对死者的伤害总和 x=120（不截断 100）",
          close(k1["win_swing"], 0.30) and close(k1["damage_total"], 120.0),
          f"{k1.get('win_swing')} / {k1.get('damage_total')}")
    check("击杀 1：对手 0 伤害 30、对手 2 伤害 90，按 y/x 分 +d",
          close(k1c[0]["contribution"], 0.075)
          and close(k1c[0]["damage"], 30.0)
          and close(k1c[0]["share"], 0.25)
          and close(k1c[2]["contribution"], 0.225)
          and close(k1c[2]["damage"], 90.0)
          and close(k1c[2]["share"], 0.75),
          str(k1c))
    check("击杀 1：死者拿 -d，且不在贡献里混入队友 / 自伤",
          close(k1c[5]["contribution"], -0.30) and k1c[5]["role"] == "victim"
          and k1c[5]["damage"] is None and k1c[5]["share"] is None
          and sorted(k1c) == [0, 2, 5],
          str(k1c))
    check("击杀 1：一条死亡的所有贡献相加 = 0",
          abs(sum(c["contribution"] for c in k1["contributions"])) < 1e-9,
          str(k1["contributions"]))
    check("击杀 2：d=.20，x=100（队友伤害与阵亡后的伤害不算）",
          close(k2["win_swing"], 0.20) and close(k2["damage_total"], 100.0),
          f"{k2.get('win_swing')} / {k2.get('damage_total')}")
    check("击杀 2：三个对手按 20/30/50 分到 +.04/+.06/+.10",
          close(k2c[5]["contribution"], 0.04) and close(k2c[5]["share"], 0.2)
          and close(k2c[6]["contribution"], 0.06) and close(k2c[6]["share"], 0.3)
          and close(k2c[7]["contribution"], 0.10) and close(k2c[7]["share"], 0.5),
          str(k2c))
    check("击杀 2：死者 1 拿 -.20，队友 / 阵亡后伤害的人都未列入贡献",
          close(k2c[1]["contribution"], -0.20)
          and sorted(k2c) == [1, 5, 6, 7], str(k2c))
    check("击杀 2：一条死亡的所有贡献相加 = 0",
          abs(sum(c["contribution"] for c in k2["contributions"])) < 1e-9,
          str(k2["contributions"]))

    bare = [dict(q) for q in probes]
    for q in bare:
        q.pop("p", None)
    no_window = st.round_kills_payload(bare)
    check("没有窗口的击杀：p / p_kill 是 None（不是 0，0 的意思是必进）",
          no_window[0]["p"] is None and no_window[0]["p_kill"] is None,
          str(no_window[0]))
    check("不传分摊明细时仍能只生成难度字段（兼容旧调用）",
          "contributions" not in no_window[0], str(no_window[0]))


def test_round_stats() -> None:
    print("\n一回合的五个指标（手算）")
    tensors, rnd, spatial = fixture()
    probes = st.kill_probes(tensors, rnd)
    _with_p(probes, [0.1, 0.75])                  # P(受害者赢)，一枪一个方向
    out = st.build_round_stats(tensors, rnd, np.arange(tensors.ticks.size),
                               spatial, probes)
    rows = {r["idx"]: r for r in out["players"]}
    check("每个人一行", len(out["players"]) == 10)

    check("击杀者 0 的击杀影响力 = +0.30（后减前）",
          close(rows[0]["kill_sum"], 0.30), str(rows[0]["kill_sum"]))
    check("回合结束那一枪：击杀者按真实胜负补 → +0.20（不是 0）",
          close(rows[5]["kill_sum"], 0.20), str(rows[5]["kill_sum"]))
    check("死者拿到同一个 Δ 的反号（玩家 5 的死亡影响力 = -0.30）",
          close(rows[5]["death_sum"], -0.30) and rows[5]["death_n"] == 1,
          f"{rows[5]['death_sum']} / {rows[5]['death_n']}")
    check("击杀者和死者的绝对值相等（一次对枪只算一个 Δ）",
          close(rows[0]["kill_sum"], -rows[5]["death_sum"]),
          f"{rows[0]['kill_sum']} / {rows[5]['death_sum']}")
    check("回合影响力按伤害分：玩家 0 从 +.30 变成 +.075（30/120）",
          close(rows[0]["round_impact"], 0.075), str(rows[0]["round_impact"]))
    check("没击杀但打了 90 伤害的对手 2 分到 +.225",
          close(rows[2]["round_impact"], 0.225), str(rows[2]["round_impact"]))
    check("又死又杀的人按两份贡献相加（玩家 5 = -.30 + .04 = -.26）",
          close(rows[5]["round_impact"], -0.26), str(rows[5]["round_impact"]))
    check("只死没杀的人就是负的（玩家 1 = -.20）",
          close(rows[1]["round_impact"], -0.20), str(rows[1]["round_impact"]))
    check("伤害贡献也分给所有同队对手（玩家 6 += .06，玩家 7 += .10）",
          close(rows[6]["round_impact"], 0.06)
          and close(rows[7]["round_impact"], 0.10),
          str([rows[6]["round_impact"], rows[7]["round_impact"]]))
    check("没有造成伤害也没有死亡的人 = 0（3 / 4 / 8 / 9）",
          all(close(rows[p]["round_impact"], 0.0) for p in (3, 4, 8, 9)),
          str([rows[p]["round_impact"] for p in (3, 4, 8, 9)]))
    check("十个人的回合影响力加起来是 0",
          abs(sum(r["round_impact"] for r in out["players"])) < 1e-9,
          str(sum(r["round_impact"] for r in out["players"])))
    check("平均击杀影响力仍保留旧口径：玩家 0 的 kill_sum / kill_n 还是 +.30 / 1",
          close(rows[0]["kill_sum"], 0.30) and rows[0]["kill_n"] == 1,
          str(rows[0]))
    check("build_round_stats 同时给出逐击杀贡献，和 player 行同一次计算",
          len(out["kill_contributions"]) == 2
          and close(out["kill_contributions"][0]["win_swing"], 0.30),
          str(out.get("kill_contributions")))

    check("站位死亡风险：活着的 8 个采样点各 0.1",
          close(rows[0]["risk_sum"], 0.8) and rows[0]["risk_n"] == 8,
          f"{rows[0]['risk_sum']} / {rows[0]['risk_n']}")
    check("站位击杀率：活着的 8 个采样点各 0.3",
          close(rows[0]["kr_sum"], 2.4) and rows[0]["kr_n"] == 8,
          f"{rows[0]['kr_sum']} / {rows[0]['kr_n']}")
    check("死去之后不再计入（玩家 3 只有 4 个活着的采样点）",
          rows[3]["risk_n"] == 4, str(rows[3]["risk_n"]))

    check("对枪评分：击杀者得 p（模型越不看好，这枪越漂亮）",
          close(rows[0]["duel_sum"], 0.1), str(rows[0]["duel_sum"]))
    check("对枪评分：受害者得 -p", close(rows[1]["duel_sum"], -0.75),
          str(rows[1]["duel_sum"]))
    check("一个人两次对枪的分相加（-0.1 + 0.75）", close(rows[5]["duel_sum"], 0.65)
          and rows[5]["duel_n"] == 2, f"{rows[5]['duel_sum']} / {rows[5]['duel_n']}")

    check("对枪次数合计 == 传统统计的 duels（一次击杀算两边）",
          sum(r["duel_n"] for r in out["players"]) == 4,
          str(sum(r["duel_n"] for r in out["players"])))
    check("一次击杀两个人加起来正好是 0（同一个 p 反号）",
          abs(rows[0]["duel_sum"] + rows[1]["duel_sum"] + rows[5]["duel_sum"]) < 1e-9,
          f"{rows[0]['duel_sum']} / {rows[1]['duel_sum']} / {rows[5]['duel_sum']}")

    # 没有窗口的对枪（`plan_duels` 跳过）没有 `p` —— 整场不进分母，不是记 0 分
    bare = [dict(q) for q in probes]
    for q in bare:
        q.pop("p", None)
    out2 = st.build_round_stats(tensors, rnd, np.arange(tensors.ticks.size),
                                spatial, bare)
    check("没有 p 的探针不进分母",
          all(r["duel_n"] == 0 for r in out2["players"]))


def test_no_events() -> None:
    print("\n没交火的回合：所有人都是 0")
    tensors, rnd, spatial = fixture()
    rnd = {**rnd, "events": {"kills": []}}
    out = st.build_round_stats(tensors, rnd, np.arange(tensors.ticks.size),
                               spatial, [])
    rows = {r["idx"]: r for r in out["players"]}
    check("没有击杀 → 没有影响力", all(r["round_impact"] == 0
                                       for r in out["players"]))
    check("没有 NaN / inf", all(np.isfinite(r["round_impact"])
                                for r in out["players"]))
    check("站位指标照旧只算活着的采样点（玩家 3 只有 4 个）",
          rows[3]["risk_n"] == 4, str(rows[3]["risk_n"]))


def test_win_at_boundaries() -> None:
    print("\n击杀落在第一个采样点之前 / 正好在采样点上 / 最后一个之后")
    ticks = np.array([0, 16, 32, 48], dtype=np.int64)
    tensors = SimpleNamespace(ticks=ticks, seconds=ticks / 64.0,
                              alive=np.ones((4, 10), dtype=bool),
                              team=np.array([0] * 5 + [1] * 5, dtype=np.int8))
    rnd = {
        "ticks": ticks.tolist(), "winner": "CT",
        "teams": ["CT"] * 5 + ["T"] * 5,
        "events": {"kills": [
            {"t": 0, "a": 0, "v": 5},      # 第一个采样点之前：前值用先验 0.5
            {"t": 16, "a": 1, "v": 6},     # 正好落在采样点上
            {"t": 49, "a": 2, "v": 7},     # ticks[-1] + 1：按真实胜负补
        ]},
    }
    spatial = {"win": np.array([0.7, 0.5, 0.5, 0.9]),
               "next_death": np.zeros((4, 11)), "next_kill": np.zeros((4, 11))}
    out = st.build_round_stats(tensors, rnd, np.arange(4), spatial, [])
    rows = {r["idx"]: r for r in out["players"]}
    check("t=0：没有前一个采样点 → 先验 0.5（.7 - .5 = +.2）",
          close(rows[0]["kill_sum"], 0.2), str(rows[0]["kill_sum"]))
    check("t=16 正好是采样点 → 击杀影响力的原始 Δ 仍是 -.2",
          close(rows[1]["kill_sum"], -0.2), str(rows[1]["kill_sum"]))
    check("t=49 在采样轴之后 → 按真实胜负补（CT 赢：1.0 - .9 = +.1）",
          close(rows[2]["kill_sum"], 0.1), str(rows[2]["kill_sum"]))
    check("t=16 的负 Δ 在回合影响力里截到 0（击杀者 / 死者都不吃负贡献）",
          close(rows[1]["round_impact"], 0.0)
          and close(rows[6]["round_impact"], 0.0),
          str([rows[1]["round_impact"], rows[6]["round_impact"]]))
    check("正向的 d 仍按死者 −d、击杀者 +d（玩家 5=-.2，玩家 7=-.1）",
          close(rows[5]["round_impact"], -0.2)
          and close(rows[7]["round_impact"], -0.1),
          str([rows[p]["round_impact"] for p in (5, 7)]))
    check("加起来还是 0",
          abs(sum(r["round_impact"] for r in out["players"])) < 1e-9,
          str(sum(r["round_impact"] for r in out["players"])))
    fallback = out["kill_contributions"][0]
    by_idx = {c["idx"]: c for c in fallback["contributions"]}
    check("没有对手伤害记录时整份 +d 兜底给击杀者（玩家 0 的 +.2）",
          close(fallback["win_swing"], 0.2)
          and close(by_idx[0]["contribution"], 0.2)
          and close(by_idx[5]["contribution"], -0.2)
          and by_idx[0]["damage"] is None and by_idx[0]["share"] is None,
          str(fallback))
    clamped = out["kill_contributions"][1]
    clamped_by_idx = {c["idx"]: c for c in clamped["contributions"]}
    check("d = max(0, Δ)：负数截为 0，且这条死亡的每个贡献都是 0",
          close(clamped["win_swing"], 0.0)
          and all(close(c["contribution"], 0.0) for c in clamped["contributions"])
          and close(clamped_by_idx[1]["contribution"], 0.0)
          and close(clamped_by_idx[6]["contribution"], 0.0),
          str(clamped))


def test_aggregate() -> None:
    print("\n聚合（一场 / 跨场）")
    tensors, rnd, spatial = fixture()
    probes = st.kill_probes(tensors, rnd)
    _with_p(probes, [0.1, 0.75])
    one = {"stats": st.build_round_stats(tensors, rnd, np.arange(tensors.ticks.size),
                                         spatial, probes)}

    agg = st.aggregate([one])
    p0 = agg["players"][0]
    check("平均击杀影响力 = 0.30 / 1", close(p0["kill_impact"], 0.3), str(p0))
    check("平均回合影响力 = 伤害分摊后的 .075 / 1 回合", close(p0["round_impact"], 0.075),
          str(p0["round_impact"]))
    check("站位死亡风险 = 0.8 / 8 = 0.1", close(p0["death_risk"], 0.1))
    check("站位击杀率 = 2.4 / 8 = 0.3", close(p0["kill_rate"], 0.3))
    check("对枪评分 = 0.1 / 1", close(p0["duel_score"], 0.1))
    check("每回合明细跟着走（击杀影响力 .30 / 回合影响力 .075）",
          len(p0["per_round"]) == 1
          and close(p0["per_round"][0]["kill_impact"], 0.3)
          and close(p0["per_round"][0]["round_impact"], 0.075))
    check("原始求和留给跨场聚合", close(p0["totals"]["kill_sum"], 0.3)
          and close(p0["totals"]["round_sum"], 0.075)
          and close(p0["totals"]["impact_sum"], 0.075), str(p0["totals"]))

    # 三个同样的回合 —— 平均回合影响力必须是"总和 / 3"，
    # 不是把每回合的平均值再平均
    two = st.aggregate([one, one, one])
    p0b = two["players"][0]
    check("三个回合的回合影响力 = 总和 / 3", close(p0b["round_impact"], 0.075),
          str(p0b["round_impact"]))
    three = st.aggregate([one, one, one])
    check("回合数累加", three["players"][0]["rounds"] == 3)

    comb = st.combine([
        {"totals": {"kill_sum": 1.0, "kill_n": 1, "round_sum": 2.0,
                    "risk_sum": 1.0, "risk_n": 10, "duel_sum": 1.0, "duel_n": 1},
         "rounds": 5},
        {"totals": {"kill_sum": 0.0, "kill_n": 1, "round_sum": 4.0,
                    "risk_sum": 2.0, "risk_n": 10, "duel_sum": 0.0, "duel_n": 1},
         "rounds": 15},
    ])
    check("跨场：击杀影响力 = 1.0 / 2", close(comb["kill_impact"], 0.5))
    check("跨场：回合影响力 = 6.0 / 20（不是两场平均值的平均）",
          close(comb["round_impact"], 0.3), str(comb["round_impact"]))
    check("跨场：站位风险 = 3.0 / 20", close(comb["death_risk"], 0.15))
    check("跨场：回合数相加", comb["rounds"] == 20)


def test_predict_match() -> None:
    print("\n整场：逐回合接起来 + 落盘缓存")
    from app.ai import service

    tensors, rnd, spatial = fixture()
    probes = st.kill_probes(tensors, rnd)
    _with_p(probes, [0.1, 0.75])
    round_stats = st.build_round_stats(tensors, rnd, np.arange(tensors.ticks.size),
                                       spatial, probes)

    data = {
        "meta": {"map": "de_test"},
        "players": [{"steamid": f"id{p}", "name": f"P{p}"} for p in range(10)],
        "rounds": [rnd, rnd],
    }

    saved = service.predict_round
    # `predict_match` 自己也要问一次模型指纹（缓存目录按 model_key 分），而真实
    # `Predictor.instance()` 会去查 `models/*.pt` —— 干净检出（CI / 新克隆）上
    # 权重根本不存在，这条会 `ModelUnavailable: 权重不存在`。整个文件的前提是
    # "不碰真权重"，所以这里连 Predictor 一起替掉（`test_routes` 也是这么做的）。
    saved_instance = service.Predictor.instance
    calls = []

    class FakePredictor:
        model_key = "testmodel"

    service.Predictor.instance = classmethod(lambda cls: FakePredictor())

    def fake_predict(d, idx, *, csz_path=None, stride=16, refresh=False, progress=None):
        calls.append(idx)
        if idx == 1 and len(calls) > 1 and fake_predict.fail_second:
            raise RuntimeError("这个回合的数据坏了")
        return {"stats": round_stats, "ok": True,
                "kills": [{"a": 0, "v": 5, "t": 48, "sec": 0.75,
                           "p": 0.1, "p_kill": 0.9}]}

    fake_predict.fail_second = True
    try:
        service.predict_round = fake_predict
        payload = st.predict_match(data, None, stride=16)
        check("两个回合都请求了", calls == [0, 1], str(calls))
        check("坏掉的那个回合被记进 errors（不拖垮整场）",
              len(payload["errors"]) == 1
              and payload["errors"][0]["round"] == 1, str(payload["errors"]))
        check("另一个回合照常汇总", payload["rounds"] == 1, str(payload["rounds"]))
        check("玩家行带上 steamid / name",
              payload["players"][0]["steamid"] == "id0"
              and payload["players"][0]["name"] == "P0")
        check("回合总数照实报（2 个，其中 1 个没算出来）",
              payload["rounds_total"] == 2)
        check("版本字段写进去了（缓存失效靠它）",
              payload["version"] == st.MATCH_VERSION
              and payload["round_version"] == service.CACHE_VERSION)
        check("模型指纹取自 Predictor（缓存目录按它分）",
              payload["model_key"] == "testmodel", str(payload.get("model_key")))
        check("逐回合击杀记录按回合下标对齐（坏掉的回合是 None）",
              payload["kills"][0][0]["p"] == 0.1 and payload["kills"][1] is None,
              str(payload.get("kills")))

        # 进度：两个回合各占一半
        seen: list[tuple[float, str]] = []
        fake_predict.fail_second = False
        calls.clear()
        st.predict_match(data, None, stride=16,
                         progress=lambda pct, msg: seen.append((pct, msg)))
        check("进度从 0 走到 1", seen[0][0] >= 0 and seen[-1][0] >= 0.99,
              f"{seen[0]} … {seen[-1]}")
        check("进度带「回合 k/N」的人话", any("回合 2/2" in m for _, m in seen),
              str([m for _, m in seen][:3]))
    finally:
        service.predict_round = saved
        service.Predictor.instance = saved_instance


def test_routes() -> None:
    print("\n路由（/api/ai/stats 与玩家页两个端点）")
    import json as _json

    from flask import Flask

    import visualizer.server as viz
    from app.ai import cache as ai_cache
    from app.ai import prewarm
    from app.ai import service, stats as ai_stats
    from app.ai.api import bp as ai_bp
    from app import stats_api

    app = Flask(__name__)
    app.register_blueprint(ai_bp)
    app.register_blueprint(stats_api.bp)
    client = app.test_client()

    # ── /api/ai/stats：没有会话 ────────────────────────────────────────
    saved_snap = viz.session_snapshot
    saved_predict = service.predict_round
    saved_instance = service.Predictor.instance
    try:
        viz.session_snapshot = lambda: None
        check("没有会话 → 400", client.get("/api/ai/stats").status_code == 400)

        tensors, rnd, spatial = fixture()
        probes = st.kill_probes(tensors, rnd)
        _with_p(probes, [0.1, 0.75])
        rs = st.build_round_stats(tensors, rnd, np.arange(tensors.ticks.size),
                                  spatial, probes)
        data = {"meta": {"map": "de_test"}, "format": "cs2.demo.v7",
                "players": [{"steamid": f"id{p}", "name": f"P{p}"} for p in range(10)],
                "rounds": [rnd]}
        viz.session_snapshot = lambda: {"data": data, "csz_path": None, "source": "x"}

        class FakePredictor:
            model_key = "testmodel"

        service.Predictor.instance = classmethod(lambda cls: FakePredictor())

        calls = []

        def fake_predict(d, idx, *, csz_path=None, stride=16, refresh=False, progress=None):
            calls.append(idx)
            return {"stats": rs, "kills": []}

        service.predict_round = fake_predict

        # 用临时目录做缓存根（不许写进真的 app/data）。故意不用
        # `tempfile.mkdtemp()`：Windows 上它按 0o700 建目录，而某些受限环境
        # （比如带 ACL 沙箱的开发机）里那种目录连自己都写不进去，症状是下面
        # 三条缓存断言报 PermissionError，看着像"缓存没写"。默认权限建目录就没这事。
        import tempfile
        import uuid

        tmp = Path(tempfile.gettempdir()) / f"aistats-{uuid.uuid4().hex[:12]}"
        tmp.mkdir()
        # 缓存根只有 `app.ai.cache.cache_root()` 一个地方说了算（`service` 只是
        # 把它 re-export 出来）；改 `service.cache_root` 不会再影响写盘路径。
        from app.ai import cache as ai_cache

        saved_root = ai_cache.cache_root
        ai_cache.cache_root = lambda: tmp
        try:
            r = client.get("/api/ai/stats")
            check("整场统计 → 200", r.status_code == 200, str(r.status_code))
            payload = r.get_json()
            check("载荷里有五组数", all(k in payload["players"][0] for k in (
                "kill_impact", "round_impact", "death_risk", "kill_rate",
                "duel_score")), str(payload.get("players", [{}])[0]))
            check("载荷带逐回合击杀记录（没有击杀的回合 = []）",
                  payload.get("kills") == [[]], str(payload.get("kills")))
            check("第一次是现算的", payload.get("cached") is False, str(payload.get("cached")))
            check("每个回合都算了一次", calls == [0], str(calls))
            check("写了比赛级缓存", len(list(tmp.rglob("*_match.json"))) == 1,
                  str(list(tmp.rglob("*"))))

            calls.clear()
            r2 = client.get("/api/ai/stats")
            payload2 = r2.get_json()
            check("第二次直接读缓存（不再跑模型）", calls == [], str(calls))
            check("缓存命中标记", payload2.get("cached") is True)
            check("两次的结果一样",
                  payload2["players"][0]["duel_score"] == payload["players"][0]["duel_score"])
        finally:
            ai_cache.cache_root = saved_root

        # ── 玩家页：传统统计 ──────────────────────────────────────────
        fake_stats = {
            "ok": True, "version": stats_api.TRAD_VERSION, "smoke_ok": True,
            "rounds": 2, "map": "de_test",
            "players": [
                {"idx": 0, "steamid": "id0", "name": "P0",
                 "kills": 3, "deaths": 1, "assists": 0, "headshots": 1,
                 "damage": 300, "damage_taken": 100, "rounds": 2,
                 "enemy_kills": 3, "enemy_deaths": 1, "duels": 4,
                 "first_kills": 1, "first_deaths": 0, "openers": 2,
                 "side_kills": 1, "side_deaths": 1, "smoke_kills": 1},
            ],
        }
        saved_demos = stats_api._player_demos
        saved_trad = stats_api.demo_trad_stats
        stats_api._player_demos = lambda sid, limit=200: [
            {"id": 1, "map_name": "de_test", "match_date": "2026-01-01",
             "filename": "a.dem", "total_rounds": 2, "csz_path": __file__},
            {"id": 2, "map_name": "de_test", "match_date": "2026-01-02",
             "filename": "b.dem", "total_rounds": 2, "csz_path": "",
             "error_msg": "源文件不存在"},
        ]
        stats_api.demo_trad_stats = lambda csz, refresh=False, progress=None, demo_id=None: fake_stats
        try:
            r = client.get("/api/library/players/id0/stats")
            check("玩家传统统计 → 200", r.status_code == 200, str(r.status_code))
            pl = r.get_json()
            check("4 场的合计里只有 1 场有数据", pl["totals"]["kills"] == 3,
                  str(pl["totals"].get("kills")))
            check("没有 .csz 的那一场记为错误", len(pl["errors"]) == 1
                  and pl["errors"][0]["error"], str(pl["errors"]))
            failed = [m for m in pl["matches"] if not m["stats"]]
            done = [m for m in pl["matches"] if m["stats"]]
            check("失败那一行自己也带着原因（页面读的是 m.error）",
                  len(failed) == 1 and "没有提取文件" in (failed[0].get("error") or "")
                  and "源文件不存在" in failed[0]["error"], str(failed))
            check("成功那一行没有 error",
                  len(done) == 1 and "error" not in done[0], str(done))
            check("比例字段是重算的（先加再除）",
                  pl["totals"]["opener_pct"] == 50.0, str(pl["totals"]["opener_pct"]))
            check("K/D 也对", pl["totals"]["kd"] == 3.0, str(pl["totals"]["kd"]))
        finally:
            stats_api._player_demos = saved_demos
            stats_api.demo_trad_stats = saved_trad

        # ── 玩家页：AI 统计（读比赛级缓存）───────────────────────────
        match_payload = {
            "ok": True, "version": ai_stats.MATCH_VERSION,
            "round_version": service.CACHE_VERSION, "cached": True,
            "players": [{"idx": 0, "steamid": "id0", "name": "P0", "rounds": 2,
                         "totals": {"kill_sum": 0.4, "kill_n": 2, "round_sum": 0.6,
                                    "risk_sum": 1.0, "risk_n": 20,
                                    "duel_sum": 0.2, "duel_n": 2},
                         "kill_impact": 0.2, "round_impact": 0.3}],
        }
        stats_api._player_demos = lambda sid, limit=200: [
            {"id": 1, "map_name": "de_test", "match_date": "2026-01-01",
             "filename": "a.dem", "csz_path": __file__},
            {"id": 2, "map_name": "de_test", "match_date": "2026-01-02",
             "filename": "b.dem", "csz_path": ""},
        ]
        saved_key = stats_api._demo_key
        saved_read = ai_cache.read_match_cache
        saved_status = prewarm.model_status
        stats_api._demo_key = lambda csz: "deadbeef"
        ai_cache.read_match_cache = lambda path, round_version: dict(match_payload)
        # 命中路径现在靠 `prewarm.model_status()` 拿模型指纹（它不加载权重），
        # 这里给一个固定的，免得依赖那 665 MB 的真权重在不在。
        prewarm.model_status = lambda: (True, None, "testmodel")
        try:
            r = client.get("/api/library/players/id0/ai")
            check("玩家 AI 统计 → 200", r.status_code == 200, str(r.status_code))
            ai = r.get_json()
            check("每个选手每场一行", len(ai["matches"]) == 2
                  and ai["matches"][0]["stats"]["rounds"] == 2)
            bad = [m for m in ai["matches"] if not m["stats"]]
            check("AI：失败那一行也带着原因", len(bad) == 1
                  and "没有提取文件" in (bad[0].get("error") or ""), str(bad))
            check("跨场汇总是从 totals 加出来的",
                  ai["totals"]["round_impact"] == 0.3,
                  str(ai["totals"]))
            check("带上是哪个选手", ai["steamid"] == "id0")
        finally:
            stats_api._demo_key = saved_key
            ai_cache.read_match_cache = saved_read
            prewarm.model_status = saved_status
            stats_api._player_demos = saved_demos
    finally:
        viz.session_snapshot = saved_snap
        service.predict_round = saved_predict
        service.Predictor.instance = saved_instance


def main() -> int:
    print("AI 数据统计（app/ai/stats.py）")
    test_probes()
    test_round_kills_payload()
    test_round_stats()
    test_no_events()
    test_win_at_boundaries()
    test_aggregate()
    test_predict_match()
    test_routes()
    print(f"\n{PASSED} passed, {len(FAILED)} failed" + (f": {FAILED}" if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
