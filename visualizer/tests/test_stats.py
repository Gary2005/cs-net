#!/usr/bin/env python3
"""
比赛统计（/api/stats）：合成用例 + 真实 .csz 的交叉验证。

这个功能有两类会出错、而且**都不会报错**的地方：

  1. **伤害口径**。`kills[].dmg` 只是致命那一枪（API.md §1.9 实测中位数 31），
     不是"造成的伤害"。用错不报错，只是 ADR 悄悄偏低 —— 而且偏低得很像真的。
     这里的判据是硬下界：**每死一个人至少掉 100 点血**，所以
     总伤害 ≥ 100 × 总死亡数。`kills[].dmg` 在真实数据上过不了这一关（见
     stats.py 的说明），`events.damage` 能过。
  2. **队伍划分**。半场会换边，按"第一回合站哪边"分会把同一队拆成两组。
     合成用例里专门造了一场换边的比赛。

真实文件那一半拿**另一份实现**（`app/metadata.py` 的记分板）对拍 K/D/A/爆头/
队伍/比分：两边算法写法不同（一个从 `kills` 数、一个也是从 `kills` 数，但分组和
胜负判定各自写了一遍），对上才说明不是自己验自己。

    python visualizer/tests/test_stats.py [/path/to/match.csz]
    CS2_CSZ=/path/to/match.csz python visualizer/tests/test_stats.py

没有 .csz 时只跑合成用例（真实数据那半打印 SKIP，不影响退出码）。
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent
_ROOT = _HERE.parent.parent
for _p in (str(_ROOT), str(_ROOT / "tools"), str(_HERE.parent)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from visualizer import economy as econ_mod  # noqa: E402
from visualizer import stats as st  # noqa: E402

# Windows 控制台默认是 GBK，中文表头和 "−" 这类字符会当场把测试打成
# UnicodeEncodeError（看着像功能坏了，其实是打印坏了）。
try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass

FAILED: list[str] = []
PASSED = 0


def check(name: str, cond: bool, detail: str = "") -> None:
    global PASSED
    if cond:
        PASSED += 1
    else:
        FAILED.append(name)
    print(f"  {'ok  ' if cond else 'FAIL'} {name}" + (f"   {detail}" if detail and not cond else ""))


# ── 合成用例 ────────────────────────────────────────────────────────────────
#
# 4 个人、2 队、3 回合，第 2 回合换边（0/1 从 CT 去 T，2/3 反过来）。
# 事件里塞进了四种"边界"数据：
#   * 自伤（a == v）    —— 两边都不该算
#   * 世界伤害（a == -1）—— 只算承伤
#   * 助攻 / 爆头
#   * 某个选手某回合完全没数据（0 值）


def synthetic_data() -> dict:
    return {
        "format": "cs2.demo.v7",
        "meta": {"map": "de_test"},
        "players": [
            {"steamid": "1", "name": "A-one"},
            {"steamid": "2", "name": "A-two"},
            {"steamid": "3", "name": "B-one"},
            {"steamid": "4", "name": "B-two"},
        ],
        "rounds": [
            {   # 第 1 回合：0 和 1 在 CT，2 和 3 在 T
                "id": 1, "winner": "CT", "end_reason": "bomb_defused",
                "round_seconds": [0.0, 30.0],
                "teams": ["CT", "CT", "T", "T"],
                "events": {
                    "kills": [
                        # 0 杀掉 2（爆头），1 助攻
                        {"t": 100, "a": 0, "v": 2, "as": 1, "w": 1, "hs": True, "dmg": 100},
                        # 3 杀掉 0
                        {"t": 200, "a": 3, "v": 0, "as": -1, "w": 1, "hs": False, "dmg": 100},
                    ],
                    "damage": [
                        {"t": 90, "a": 0, "v": 2, "hp": 40, "w": 1},
                        {"t": 95, "a": 1, "v": 2, "hp": 20, "w": 1},
                        {"t": 100, "a": 0, "v": 2, "hp": 100, "w": 1},  # 致命一枪：只掉 40
                        {"t": 150, "a": 3, "v": 0, "hp": 30, "w": 1},
                        {"t": 200, "a": 3, "v": 0, "hp": 100, "w": 1},  # 致命一枪：只掉 70
                    ],
                },
            },
            {   # 第 2 回合：换边。自伤 / 世界伤害放在这一回合，免得污染第 1 回合的
                #      「承伤 ≤ 100 × 死亡数」守恒检查（世界伤害不算任何人的输出）。
                "id": 2, "winner": "T", "end_reason": "bomb_exploded",
                "round_seconds": [0.0, 41.5],
                "teams": ["T", "T", "CT", "CT"],
                "events": {
                    "kills": [
                        {"t": 300, "a": 2, "v": 0, "as": 3, "w": 2, "hs": False, "dmg": 100},
                    ],
                    "damage": [
                        # 按 tick 顺序（stats.py 假定事件已经按时间排好）
                        {"t": 290, "a": 0, "v": 0, "hp": 55, "w": 9},    # 自伤：不计分
                        {"t": 300, "a": 2, "v": 0, "hp": 100, "w": 2},   # 满血 100 → 掉光
                        {"t": 310, "a": -1, "v": 0, "hp": 17, "w": 0},   # 血槽已空 → 记 0
                        {"t": 360, "a": -1, "v": 1, "hp": 17, "w": 0},   # 世界伤害：只算承伤
                    ],
                },
            },
            {   # 第 3 回合：什么事件都没有（0 值那一路），T 赢
                "id": 3, "winner": "T", "end_reason": "t_win",
                "round_seconds": [0.0, 20.0],
                "teams": ["CT", "CT", "T", "T"],
                "events": {},
            },
        ],
    }


def test_synthetic() -> None:
    print("\n合成用例：换边 / 助攻 / 自伤 / 世界伤害")
    s = st.build_stats(synthetic_data())
    players = {p["name"]: p for p in s["players"]}

    check("回合数 = 3", s["rounds"] == 3)
    check("地图透传", s["map"] == "de_test")

    # ── 队伍：换边之后仍然是同一队（这正是 team_groups 存在的理由）────────
    check("分成两队", len(s["teams"]) == 2, f"{s['teams']}")
    check("A-one / A-two 同队", s["players"][0]["team"] == s["players"][1]["team"],
          f"{[p['team'] for p in s['players']]}")
    check("B-one / B-two 同队", s["players"][2]["team"] == s["players"][3]["team"])
    check("两队不是同一队", s["players"][0]["team"] != s["players"][2]["team"])
    check("每队 2 人", sorted(len(t["players"]) for t in s["teams"]) == [2, 2])
    check("队伍覆盖了每个选手且不重复",
          sorted(i for t in s["teams"] for i in t["players"]) == [0, 1, 2, 3])
    check("比分 = 按 winner 数出来的（CT 先的队 2 分）",
          s["teams"][0]["score"] == 2 and s["teams"][1]["score"] == 1,
          f"{[t['score'] for t in s['teams']]}")
    check("side0 记的是开场那一边", s["teams"][0]["side0"] == "CT"
          and s["teams"][1]["side0"] == "T", f"{[t['side0'] for t in s['teams']]}")

    # ── 合计 ──────────────────────────────────────────────────────────────
    #
    # 手工数一遍（这就是那份合成数据里发生的事；伤害按**剩余血量**截断）：
    #   r1: 0 杀 2（爆头，1 助攻）；3 杀 0
    #       B-one 掉血：40 + 20 + 100=160 → 截断成 40 + 20 + 40（血槽只有 100）
    #       A-one 掉血：30 + 100=130       → 截断成 30 + 70
    #   r2: 2 杀 0（3 助攻）—— A-one 满血，被打 100，正好掉光；另有自伤 55 与
    #       两个世界伤害 17（A-one / A-two 各一个，满血所以全额扣）
    #   r3: 无事发生
    # 于是 —— 0: 1杀2死, 造成 100, 承伤 100+100（世界伤害不计）
    #          1: 0杀0死1助攻, 造成 20, 承伤 17（世界伤害）
    #          2: 1杀1死, 造成 100, 承伤 100
    #          3: 1杀0死1助攻, 造成 100, 承伤 0
    a1 = players["A-one"]
    b1, b2 = players["B-one"], players["B-two"]
    check("A-one: K/D/A = 1/2/0", (a1["kills"], a1["deaths"], a1["assists"]) == (1, 2, 0),
          f"{a1['kills']}/{a1['deaths']}/{a1['assists']}")
    check("A-one: 1 个爆头", a1["headshots"] == 1)
    check("A-two: 1 个助攻、没有击杀", players["A-two"]["assists"] == 1
          and players["A-two"]["kills"] == 0)
    check("B-one: 1 杀 1 死 0 助攻", (b1["kills"], b1["deaths"], b1["assists"]) == (1, 1, 0),
          f"{b1['kills']}/{b1['deaths']}/{b1['assists']}")
    check("B-two: 1 杀 0 死 1 助攻", (b2["kills"], b2["deaths"], b2["assists"]) == (1, 0, 1),
          f"{b2['kills']}/{b2['deaths']}/{b2['assists']}")

    # A-one 造成：r1 打 B-one 40 + 40（最后一枪时对方只剩 40 血，所以只记 40）
    # ＋ r2 打 A-one 100；自伤那 55 不算
    check("致命一枪按剩余血量截断（A-one 伤害 = 80，不是 40+100）",
          a1["damage"] == 80, f"{a1['damage']}")
    # A-one 承受：r1 被 B-two 打 30 + 70（第 2 枪只掉 70），r2 被 B-one 打 100
    check("A-one 承伤 = 200（两回合各掉光一次）", a1["damage_taken"] == 200,
          f"{a1['damage_taken']}")
    check("A-two 承伤含世界伤害（17）", players["A-two"]["damage_taken"] == 17,
          f"{players['A-two']['damage_taken']}")
    check("每个选手的输出都对得上（世界伤害不算谁的输出）",
          [p["damage"] for p in s["players"]] == [80, 20, 100, 100],
          f"{[p['damage'] for p in s['players']]}")
    check("每个人的承伤也对得上",
          [p["damage_taken"] for p in s["players"]] == [200, 17, 100, 0],
          f"{[p['damage_taken'] for p in s['players']]}")
    # 截断之后：一个人的承伤不可能超过 100 × 他的死亡数（一回合一条命，死了才掉光 100）
    def _cap(r, i):
        return 100 * r["deaths"][i] if r["deaths"][i] else 100

    check("每回合每人的承伤 ≤ 100（没死）/ 100 × 死亡数（死了）",
          all(r["damage_taken"][i] <= _cap(r, i)
              for r in s["per_round"] for i in range(4)),
          f"{[(r['damage_taken'], r['deaths']) for r in s['per_round']]}")
    # 伤害守恒：截断是对称的，所以造成之和**正好**等于承受之和（世界伤害只进后者）
    check("造成之和 + 世界伤害 == 承受之和（截断后守恒）",
          sum(p["damage"] for p in s["players"]) + 17
          == sum(p["damage_taken"] for p in s["players"]),
          f"{sum(p['damage'] for p in s['players'])} vs "
          f"{sum(p['damage_taken'] for p in s['players'])}")

    # ── 派生公式（和玩家页一致）───────────────────────────────────────────
    check("ADR = 伤害 / 回合数（80/3 = 26.7）", a1["adr"] == 26.7, f"{a1['adr']}")
    check("KPR = 击杀 / 回合数（1/3 = 0.33）", a1["kpr"] == 0.33, f"{a1['kpr']}")
    check("K/D = 1/2 = 0.5", a1["kd"] == 0.5, f"{a1['kd']}")
    check("0 死亡时 K/D 退化成击杀数", b2["kd"] == 1.0, f"{b2['kd']}")
    check("爆头率 = 爆头/击杀 = 100%", a1["hs_pct"] == 100.0, f"{a1['hs_pct']}")
    check("0 击杀时爆头率是 0 而不是除零",
          all(p["hs_pct"] == 0 or p["kills"] for p in s["players"]))
    check("ADR / KPR 的分母是整场回合数，不是这个人出场的回合数",
          players["A-two"]["adr"] == round(20 / 3, 1), f"{players['A-two']['adr']}")

    # ── 每回合 ────────────────────────────────────────────────────────────
    pr = s["per_round"]
    check("每回合都有一条", len(pr) == 3)
    check("每回合的四个数组都按人数对齐",
          all(len(r[k]) == 4 for r in pr for k in ("kills", "deaths", "damage", "damage_taken")))
    check("回合 1 的击杀落在下标 0 和 3 上",
          pr[0]["kills"] == [1, 0, 0, 1], f"{pr[0]['kills']}")
    check("回合 1 的死亡落在下标 0 和 2 上",
          pr[0]["deaths"] == [1, 0, 1, 0], f"{pr[0]['deaths']}")
    check("回合 1 的伤害按人分开（助攻先削血，致命一枪只记剩下的）",
          pr[0]["damage"] == [80, 20, 0, 100], f"{pr[0]['damage']}")
    check("回合 1 的承伤按人分开（B-one 100 / A-one 100）",
          pr[0]["damage_taken"] == [100, 0, 100, 0], f"{pr[0]['damage_taken']}")
    check("回合 1 里单人承伤没有超过 100（死一次最多掉 100 血）",
          all(v <= 100 for v in pr[0]["damage_taken"]), f"{pr[0]['damage_taken']}")
    check("回合 2 的击杀 / 死亡按下标落位",
          pr[1]["kills"] == [0, 0, 1, 0] and pr[1]["deaths"] == [1, 0, 0, 0],
          f"{pr[1]['kills']} / {pr[1]['deaths']}")
    # 第 2 回合的三人各自掉血：A-one 满血被击杀 100、之后世界伤害 17 记 0（槽已空）；
    # A-two 只挨了一个世界伤害 17；B-two 没有事件
    check("回合 2 的承伤：血槽空了就不再扣，世界伤害只算承伤",
          pr[1]["damage_taken"] == [100, 17, 0, 0], f"{pr[1]['damage_taken']}")
    check("没有事件的回合全是 0",
          pr[2]["kills"] == [0, 0, 0, 0] and pr[2]["damage"] == [0, 0, 0, 0])
    check("回合时长取 round_seconds 最后一项", pr[1]["duration"] == 41.5, f"{pr[1]['duration']}")
    check("回合 winner / 结束原因透传",
          pr[1]["winner"] == "T" and pr[1]["end_reason"] == "bomb_exploded")

    # 每回合之和必须等于合计：两处对各写一遍，最容易在这里分叉
    for key, total_key in (("kills", "kills"), ("deaths", "deaths"),
                           ("damage", "damage"), ("damage_taken", "damage_taken")):
        summed = [sum(r[key][i] for r in pr) for i in range(4)]
        check(f"每回合的 {key} 之和 == 合计",
              summed == [p[total_key] for p in s["players"]],
              f"{summed} vs {[p[total_key] for p in s['players']]}")

    # 空数据不该炸
    empty = st.build_stats({"players": [], "rounds": [], "meta": {}})
    check("空数据返回空表而不是抛异常",
          empty["players"] == [] and empty["teams"] == [] and empty["per_round"] == [])


# ── 双边影响力 / 手枪局 ───────────────────────────────────────────────────────────
#
# 合成数据正好是「打一回合就换边」，所以它同时是手枪局判定的一个用例：
# 第一回合和换边后的那一回合是手枪局，两回合都不该被算成别的。

def test_sides() -> None:
    print("\n双边影响力 / 手枪局")
    s = st.build_stats(synthetic_data(), smoke=False)
    p0 = s["players"][0]

    check("手枪局 = 第一回合 + 换边后的第一回合",
          s["pistol_rounds"] == [0, 1], f"{s['pistol_rounds']}")
    check("CT / T 的回合数加起来 == 出场回合数",
          p0["sides"]["CT"]["rounds"] + p0["sides"]["T"]["rounds"] == p0["rounds"],
          f"{p0['sides']} vs {p0['rounds']}")
    check("第 1、3 回合站 CT", p0["sides"]["CT"]["rounds"] == 2, str(p0["sides"]["CT"]))
    check("第 2 回合站 T", p0["sides"]["T"]["rounds"] == 1, str(p0["sides"]["T"]))
    check("CT 赢了一回合，胜率 50%",
          p0["sides"]["CT"]["wins"] == 1 and p0["sides"]["CT"]["win_pct"] == 50.0,
          str(p0["sides"]["CT"]))
    check("T 那一回合也赢了，胜率 100%",
          p0["sides"]["T"]["wins"] == 1 and p0["sides"]["T"]["win_pct"] == 100.0,
          str(p0["sides"]["T"]))
    check("击杀按边分：CT 1 个、T 0 个",
          p0["sides"]["CT"]["kills"] == 1 and p0["sides"]["T"]["kills"] == 0,
          str([p0["sides"]["CT"]["kills"], p0["sides"]["T"]["kills"]]))
    check("存活率：CT 两回合死了一次、T 那回合也死了",
          p0["sides"]["CT"]["survival_pct"] == 50.0
          and p0["sides"]["T"]["survival_pct"] == 0.0,
          str([p0["sides"]["CT"]["survival_pct"], p0["sides"]["T"]["survival_pct"]]))
    check("手枪局是两回合、赢了两回合",
          p0["pistol"]["rounds"] == 2 and p0["pistol"]["wins"] == 2,
          str(p0["pistol"]))

    # 每个人每一边的回合数之和 == 这一边在这一场出现的回合数 × 人数
    ct_total = sum(p["sides"]["CT"]["rounds"] for p in s["players"])
    check("CT 那边的总回合数 = 站 CT 的人数 × 回合数", ct_total == 2 * 3,
          f"{ct_total}")

    print("\n手枪局判定的边界")
    check("没有回合就没有手枪局", st.pistol_rounds([]) == [])
    # 只录到一个半场：只认第一回合，别把第 13 回合的强起叫成手枪局
    one_half = [{"teams": ["CT", "T"], "winner": "CT"} for _ in range(3)]
    check("只录半场时手枪局是 [0]", st.pistol_rounds(one_half) == [0],
          f"{st.pistol_rounds(one_half)}")
    check("没有阵营信息时手枪局是 [0]",
          st.pistol_rounds([{"teams": [], "winner": "T"}]) == [0])
    # 加时不额外算手枪局：换边只在常规时间发生过一次
    mr12 = ([{"teams": ["CT", "T"], "winner": "CT"} for _ in range(12)]
            + [{"teams": ["T", "CT"], "winner": "T"} for _ in range(3)]
            + [{"teams": ["CT", "T"], "winner": "CT"} for _ in range(3)])
    check("MR12 的手枪局是第 1 和第 13 回合", st.pistol_rounds(mr12) == [0, 12],
          f"{st.pistol_rounds(mr12)}")


# ── 热身 ────────────────────────────────────────────────────────────────────
#
# 对战平台（5E）会把赛前热身整段录进 demo，而**热身和第一回合都报
# `total_rounds_played == 0`**。真实例子（g161-…_de_inferno.dem）：热身 71 次
# 击杀、正赛 115 次，不裁掉的话第一回合的 K/D 直接翻倍，而且不报任何错。
#
# 判据是"tick 早于本回合第一个采样点"—— `.csz` 里每个回合的 `ticks[0]` 就是它
# 自己的 `round_freeze_end`，比它早的事件只可能是热身。


def warmup_data() -> dict:
    ticks = list(range(1000, 1011))
    blank = {"x": [0.0] * 11, "y": [0.0] * 11, "z": [0.0] * 11, "yaw": [0.0] * 11,
             "pitch": [0.0] * 11, "hp": [100.0] * 11, "alive": [True] * 11}
    return {
        "format": "cs2.demo.v7",
        "meta": {"map": "de_test", "tickrate": 64},
        "players": [{"steamid": str(i), "name": f"P{i}"} for i in range(4)],
        "rounds": [{
            "id": 0, "winner": "CT", "end_reason": "t_killed",
            "ticks": ticks,
            "round_seconds": [round((x - 1000) / 64.0, 6) for x in ticks],
            "teams": ["CT", "CT", "T", "T"],
            "players": [dict(blank) for _ in range(4)],
            "events": {
                "kills": [
                    # 热身：全都发生在回合开始之前，只是被算进了 round 0 的桶里
                    {"t": 300, "a": 0, "v": 1, "as": -1, "w": 1, "hs": False, "dmg": 100},
                    {"t": 400, "a": 2, "v": 3, "as": -1, "w": 1, "hs": True, "dmg": 100},
                    # 正赛：唯一一条
                    {"t": 1005, "a": 0, "v": 2, "as": -1, "w": 1, "hs": False, "dmg": 100},
                ],
                "damage": [
                    {"t": 350, "a": 1, "v": 0, "hp": 40, "w": 1},
                    {"t": 1005, "a": 0, "v": 2, "hp": 100, "w": 1},
                ],
            },
        }],
    }


def _round(teams, winner, lo, kills, hi=None):
    """一个只有击杀事件、没有伤害事件的回合（不碰地图几何）。"""
    return {"teams": teams, "winner": winner, "ticks": [lo, hi or lo + 100],
            "round_seconds": [0.0, 20.0],
            "events": {"kills": kills, "damage": []}}


def _kill(t, a, v, **extra):
    event = {"t": t, "a": a, "v": v, "as": -1, "w": 1, "hs": False, "dmg": 100}
    event.update(extra)
    return event


def test_scoreboard() -> None:
    """KAST / 多杀 / 残局 / 补枪 / 评分。"""
    def eq(name, got, want):
        check(name, got == want, f"got {got!r}, want {want!r}")

    print("\nKAST / 多杀 / 残局 / 补枪")
    players = [{"steamid": str(i), "name": f"P{i}"} for i in range(4)]
    data = {
        "players": players,
        "meta": {"tickrate": 64.0, "map": "de_test"},
        "rounds": [
            # R1：0 杀 2；3 反杀 0（0 的阵亡被 1 补掉）；1 杀 3 → CT 赢
            _round(["CT", "CT", "T", "T"], "CT", 100, [
                _kill(100, 0, 2), _kill(110, 3, 0), _kill(120, 1, 3)]),
            # R2：换边后 T 赢，CT 两人被逐个击杀，没人补枪
            _round(["T", "T", "CT", "CT"], "T", 300, [
                _kill(300, 0, 2), _kill(310, 1, 3)]),
        ],
    }
    s = st.build_stats(data, smoke=False)
    p = {x["name"]: x for x in s["players"]}

    check("KAST 的分母是在场回合数", p["P0"]["kast_rounds"] == 2, str(p["P0"]["kast_rounds"]))
    check("P0 两回合都记进 KAST", p["P0"]["kast_pct"] == 100.0, str(p["P0"]))
    check("P2 第一回合是被补掉的（T），第二回合什么都没做", p["P2"]["kast_pct"] == 50.0,
          str(p["P2"]["kast_pct"]))
    eq("被补掉的阵亡数", p["P0"]["trades"], 1)
    eq("补枪率 = 被补掉 / 阵亡", p["P0"]["trade_pct"], 100.0)
    eq("P3 的阵亡没有被补", p["P3"]["trades"], 0)
    eq("残局：P1 一个人打 1v1 赢了", (p["P1"]["clutch_wins"], p["P1"]["clutch_tries"]), (1, 1))
    eq("残局：P3 两次都是 1v2", (p["P3"]["clutch_wins"], p["P3"]["clutch_tries"]), (0, 2))
    eq("多杀：这两回合最多一杀", p["P0"]["multi_kills"], 0)
    check("评分落在合理区间（0 < rating < 3）", 0 < p["P0"]["rating"] < 3, str(p["P0"]["rating"]))
    check("Impact 按公式算（0 助攻、0.5 KPR 的 P2 低于基线，为负）",
          p["P2"]["impact"] < 0, str(p["P2"]["impact"]))

    print("\n多杀档位")
    five = [_kill(100 + i * 5, 0, 5 + i) for i in range(5)]
    data5 = {
        "players": [{"steamid": str(i), "name": f"P{i}"} for i in range(10)],
        "meta": {"tickrate": 64.0, "map": "de_test"},
        "rounds": [
            _round(["CT"] * 5 + ["T"] * 5, "CT", 100, five),
            _round(["CT"] * 5 + ["T"] * 5, "CT", 300,
                   [_kill(300, 1, 5), _kill(310, 1, 6), _kill(320, 1, 7)]),
        ],
    }
    s5 = st.build_stats(data5, smoke=False)
    q = {x["name"]: x for x in s5["players"]}
    eq("五杀单独一档", (q["P0"]["multi_5"], q["P0"]["multi_kills"]), (1, 1))
    eq("三杀单独一档", (q["P1"]["multi_3"], q["P1"]["multi_kills"]), (1, 1))
    eq("两杀档不会被三杀带出来", q["P1"]["multi_2"], 0)
    check("五杀的评分高于三杀的", q["P0"]["rating"] > q["P1"]["rating"],
          f'{q["P0"]["rating"]} vs {q["P1"]["rating"]}')

    print("\n补枪的 5 秒窗口")
    span = int(st.TRADE_WINDOW_SEC * 64)
    inside = {
        "players": players,
        "meta": {"tickrate": 64.0, "map": "de_test"},
        "rounds": [_round(["CT", "CT", "T", "T"], "CT", 100, [
            _kill(100, 2, 0),                      # 2 杀 0
            _kill(100 + span - 1, 1, 2),           # 1 在窗口内补掉 2
        ], hi=100 + span + 10)],
    }
    eq("窗口内：算被补", st.build_stats(inside, smoke=False)["players"][0]["trades"], 1)
    outside = {
        "players": players,
        "meta": {"tickrate": 64.0, "map": "de_test"},
        "rounds": [_round(["CT", "CT", "T", "T"], "CT", 100, [
            _kill(100, 2, 0),
            _kill(100 + span + 1, 1, 2),           # 晚了一 tick
        ], hi=100 + span + 10)],
    }
    eq("窗口外：不算被补", st.build_stats(outside, smoke=False)["players"][0]["trades"], 0)

    print("\n评分公式")
    from visualizer import rating as rt
    eq("Impact = 2.13×KPR + 0.42×APR − 0.41", round(rt.impact(1.0, 0.0), 2), 1.72)
    eq("Rating 用百分数 KAST", round(rt.rating(100.0, 1.0, 0.0, 1.72, 100.0), 2), 1.98)
    eq("极端数据不会给出负分", rt.rating(0.0, 0.0, 1.0, -0.41, 0.0), 0.0)


def test_warmup() -> None:
    print("\n热身不算进比赛数据（5E 这类平台会录热身）")
    s = st.build_stats(warmup_data(), smoke=False)
    p = {x["name"]: x for x in s["players"]}

    check("热身击杀不进 K/D",
          (p["P0"]["kills"], p["P2"]["kills"]) == (1, 0),
          f"{[(x['name'], x['kills']) for x in s['players']]}")
    check("热身死亡也不记",
          (p["P1"]["deaths"], p["P3"]["deaths"]) == (0, 0),
          f"{[(x['name'], x['deaths']) for x in s['players']]}")
    check("热身伤害不进 ADR / 承伤",
          (p["P0"]["damage_taken"], p["P2"]["damage_taken"]) == (0, 100),
          f"{[(x['name'], x['damage_taken']) for x in s['players']]}")
    check("正赛那一条照常算",
          (p["P0"]["kills"], p["P2"]["deaths"]) == (1, 1))
    check("被丢掉的条数报出来了（前端拿它解释和平台的差异）",
          (s["warmup_kills"], s["warmup_damage"]) == (2, 1),
          f"{s['warmup_kills']} / {s['warmup_damage']}")
    check("每回合的数组也是干净的",
          s["per_round"][0]["kills"] == [1, 0, 0, 0], f"{s['per_round'][0]['kills']}")
    # 没有 ticks 的数据（老 .csz / 手搓夹具）不裁，否则会把整场都算成热身
    legacy = warmup_data()
    legacy["rounds"][0].pop("ticks")
    check("没有 ticks 时不裁任何事件",
          st.build_stats(legacy, smoke=False)["warmup_kills"] == 0)


# ── 新指标：首杀 / 先手开枪 / 侧背身 / 穿烟 ──────────────────────────────────
#
# 合成用例（**和上面那场无关**，另造一场 4 人 / 1 回合的比赛），每个数都是手算的：
#
#   采样轴：ticks 100..110（11 帧，逐 tick），tickrate 64 → 4 s 窗口 = 256 tick
#   位置：0(100,0) 1(0,100) 2(0,0) 3(100,100)，整回合不动
#
#   击杀 A：t=108 玩家 0 杀 2
#       伤害   t=102  2 → 0      ← 受害者先开的枪
#              t=106  0 → 2      ← 击杀者第一次打到受害者（侧背身判定时刻）
#              t=108  0 → 2      （致命一枪）
#       受害者 2 在 t=106 的 yaw = 90°（朝 +Y），杀伤者 0 在 +X 方向 → 夹角 90°
#       期望：先手 = 2；侧背身 → 0 的 side_kills +1、2 的 side_deaths +1
#
#   击杀 B：t=109 玩家 3 杀 1
#       伤害   t=105  1 → 3      ← 先手 = 1
#              t=107  3 → 1      ← 判定时刻
#       受害者 1 在 t=107 的 yaw = 0°（朝 +X），杀人者 3 也在 +X → 夹角 0°，不算侧背身
#
#   另外塞三条**必须被排除**的击杀：自杀（a==v）、队友击杀（0 杀 1，两人都 CT）、
#   落在采样范围外的一条（t=9999）。


def extras_data() -> dict:
    n, t = 4, list(range(100, 111))
    secs = [round((x - 100) / 64.0, 6) for x in t]

    def rec(x, y, yaw=0.0, yaw_at=None):
        """一个玩家的列式记录；`yaw_at` 覆盖某一帧的 yaw。"""
        y = [yaw] * len(t)
        for tick, val in (yaw_at or {}).items():
            y[tick - 100] = val
        return {"x": [x] * len(t), "y": y, "z": [0.0] * len(t),
                "yaw": y, "pitch": [0.0] * len(t), "hp": [100.0] * len(t),
                "alive": [True] * len(t)}

    return {
        "format": "cs2.demo.v7",
        "meta": {"map": "de_test", "tickrate": 64},
        "players": [{"steamid": str(i), "name": f"P{i}"} for i in range(n)],
        "rounds": [{
            "id": 1, "winner": "CT", "end_reason": "t_killed",
            "ticks": t, "round_seconds": secs,
            "teams": ["CT", "CT", "T", "T"],
            "players": [
                rec(100, 0),                       # 0：靠 +X 一边
                rec(0, 100),                       # 1：靠 +Y 一边
                rec(0, 0, yaw_at={106: 90.0}),     # 2：被 0 打，判定那一刻朝 +Y
                rec(100, 100),                     # 3
            ],
            "events": {
                "kills": [
                    {"t": 108, "a": 0, "v": 2, "as": -1, "w": 1, "hs": False, "dmg": 100},
                    {"t": 109, "a": 3, "v": 1, "as": -1, "w": 1, "hs": False, "dmg": 100},
                    {"t": 109, "a": 1, "v": 1, "as": -1, "w": 9, "hs": False, "dmg": 50},
                    {"t": 109, "a": 0, "v": 1, "as": -1, "w": 1, "hs": False, "dmg": 30},
                    {"t": 9999, "a": 2, "v": 3, "as": -1, "w": 1, "hs": False, "dmg": 100},
                ],
                "damage": [
                    {"t": 102, "a": 2, "v": 0, "hp": 30, "w": 1},
                    {"t": 105, "a": 1, "v": 3, "hp": 20, "w": 1},
                    {"t": 106, "a": 0, "v": 2, "hp": 40, "w": 1},
                    {"t": 107, "a": 3, "v": 1, "hp": 35, "w": 1},
                    {"t": 108, "a": 0, "v": 2, "hp": 60, "w": 1},
                    {"t": 109, "a": 3, "v": 1, "hp": 80, "w": 1},
                ],
            },
        }],
    }


def test_extras() -> None:
    print("\n新指标：首杀 / 先手开枪 / 侧背身（合成用例，手算）")
    # 合成数据里没有地图几何，穿烟那一列整块关掉（见 build_stats 的 smoke 参数）
    s = st.build_stats(extras_data(), smoke=False)
    p = {x["name"]: x for x in s["players"]}
    r = s["per_round"][0]

    check("穿烟判定关掉时 smoke_ok = False（前端显示「—」）", s["smoke_ok"] is False)
    check("穿烟关掉时穿烟击杀全是 0",
          all(x["smoke_kills"] == 0 for x in s["players"]))
    check("首杀只记第一个击杀的击杀方（0）", p["P0"]["first_kills"] == 1
          and sum(x["first_kills"] for x in s["players"]) == 1,
          f"{[x['first_kills'] for x in s['players']]}")
    check("首死记第一个被击杀的人（2）", p["P2"]["first_deaths"] == 1
          and sum(x["first_deaths"] for x in s["players"]) == 1)
    check("击杀总表：自杀不算击杀，队友击杀 / 回合外的仍是老口径",
          [x["kills"] for x in s["players"]] == [2, 0, 1, 1],
          f"{[x['kills'] for x in s['players']]}")
    check("自杀仍然算死亡",
          [x["deaths"] for x in s["players"]] == [0, 3, 1, 1],
          f"{[x['deaths'] for x in s['players']]}")
    check("对枪击杀只数敌人的（自杀 / 队友击杀 / 回合外都不算）",
          [x["enemy_kills"] for x in s["players"]] == [1, 0, 0, 1],
          f"{[x['enemy_kills'] for x in s['players']]}")
    check("对枪死亡同理",
          [x["enemy_deaths"] for x in s["players"]] == [0, 1, 1, 0],
          f"{[x['enemy_deaths'] for x in s['players']]}")
    check("duels = 造成 + 被造成",
          all(x["duels"] == x["enemy_kills"] + x["enemy_deaths"] for x in s["players"]))
    check("先手开枪：受害者先开的枪算受害者（P2）", p["P2"]["openers"] == 1
          and p["P0"]["openers"] == 0,
          f"{[(x['name'], x['openers']) for x in s['players']]}")
    check("先手开枪：另一场对枪的先手是 P1", p["P1"]["openers"] == 1
          and p["P3"]["openers"] == 0)
    check("每场对枪恰好一个先手（合计 == 对枪数）",
          sum(x["openers"] for x in s["players"]) == 2,
          f"{sum(x['openers'] for x in s['players'])}")
    check("先手占比 = openers / duels",
          p["P0"]["opener_pct"] == 0.0 and p["P2"]["opener_pct"] == 100.0,
          f"{[(x['name'], x['opener_pct']) for x in s['players']]}")
    check("侧背身击杀：受害者朝 +Y、击杀者在 +X（90°）→ P0 记 1 个",
          p["P0"]["side_kills"] == 1, f"{p['P0']['side_kills']}")
    check("侧背身被击杀：同一件事的另一端 → P2 记 1 个", p["P2"]["side_deaths"] == 1)
    check("侧背身：另一个击杀的夹角是 0°（正对着），两边都不记",
          p["P3"]["side_kills"] == 0 and p["P1"]["side_deaths"] == 0,
          f"{p['P3']['side_kills']} / {p['P1']['side_deaths']}")
    check("侧背身击杀之和 == 被击杀之和（同一个事件的两个计数器）",
          sum(x["side_kills"] for x in s["players"])
          == sum(x["side_deaths"] for x in s["players"]) == 1)
    check("侧背身占比 = side_kills / enemy_kills",
          p["P0"]["side_kill_pct"] == 100.0 and p["P3"]["side_kill_pct"] == 0.0)
    check("侧背身被击杀占比 = side_deaths / enemy_deaths",
          p["P2"]["side_death_pct"] == 100.0 and p["P1"]["side_death_pct"] == 0.0)

    # ── 每回合那一份必须和合计对得上（两处各写一遍，最容易在这里分叉）────
    for key in st.EXTRA_KEYS:
        check(f"每回合的 {key} 和合计一致",
              r[key] == [x[key] for x in s["players"]],
              f"{r[key]} vs {[x[key] for x in s['players']]}")

    # 空 / 缺列不该炸：老数据里没有 ticks 和 players 列（合成用例就是这种）
    legacy = extras_data()
    legacy["rounds"][0].pop("ticks")
    legacy["rounds"][0].pop("players")
    ls = st.build_stats(legacy, smoke=False)
    check("没有 ticks / players 列时新指标给 0，不抛异常",
          all(x["enemy_kills"] == 0 and x["openers"] == 0 for x in ls["players"]))


# ── 对位矩阵：全部 / 首杀 / AWP ─────────────────────────────────────────────
#
# 复用 extras_data 的四人、一回合样本（2 个有效的对枪击杀 + 自伤 / 队友 /
# 回合外各一条）。把第二枪改成 AK，用来区分「全部」与「AWP」：
#   0(CT) → 2(T) @108，AWP   ：全场第一枪、也是首杀
#   3(T)  → 1(CT) @109，AK   ：第二条有效对枪击杀，不是首杀、不是 AWP
def test_matchups() -> None:
    print("\n对位矩阵：全部 / 首杀 / AWP")
    data = extras_data()
    data["weapons"] = {"AWP": 1, "AK-47": 2}
    for kill in data["rounds"][0]["events"]["kills"]:
        if kill["a"] == 3 and kill["v"] == 1:
            kill["w"] = 2
    s = st.build_stats(data, smoke=False)
    m = s["matchups"]
    n = len(s["players"])

    check("matchups 三个模式都是 n×n 矩阵，awp 可用",
          all(len(m[k]) == n and all(len(row) == n for row in m[k])
              for k in st.MATCHUP_MODES) and m["awp_ok"] is True)
    check("全部模式只记两枪有效对枪：0→2 与 3→1",
          sum(map(sum, m["all"])) == 2
          and m["all"][0][2] == 1 and m["all"][3][1] == 1,
          str(m["all"]))
    check("自杀 / 队友击杀 / 回合外击杀没有进矩阵",
          m["all"][1][1] == 0 and m["all"][0][1] == 0 and m["all"][2][3] == 0,
          str(m["all"]))
    check("首杀模式只记本回合第一条对枪击杀（0→2）",
          sum(map(sum, m["first"])) == 1
          and m["first"][0][2] == 1 and m["first"][3][1] == 0,
          str(m["first"]))
    check("AWP 模式按击杀者武器认：只记 0→2，AK 的 3→1 不算",
          sum(map(sum, m["awp"])) == 1
          and m["awp"][0][2] == 1 and m["awp"][3][1] == 0,
          str(m["awp"]))
    check("AWP / 首杀都是全部对位击杀的子集，对角线为 0",
          all(m["awp"][i][j] <= m["all"][i][j]
              and m["first"][i][j] <= m["all"][i][j]
              and m["all"][i][i] == 0
              for i in range(n) for j in range(n)))
    check("全部模式每行之和 == enemy_kills，每列之和 == enemy_deaths",
          [sum(row) for row in m["all"]] == [p["enemy_kills"] for p in s["players"]]
          and [sum(m["all"][i][j] for i in range(n)) for j in range(n)]
          == [p["enemy_deaths"] for p in s["players"]])
    check("首杀模式每行 / 每列之和 == first_kills / first_deaths",
          [sum(row) for row in m["first"]] == [p["first_kills"] for p in s["players"]]
          and [sum(m["first"][i][j] for i in range(n)) for j in range(n)]
          == [p["first_deaths"] for p in s["players"]])

    legacy = extras_data()       # 老数据没有 weapons → 不能把「没算」当成 0
    lm = st.build_stats(legacy, smoke=False)["matchups"]
    check("没有武器清单时 awp_ok=False，awp 全 0，all 不受影响",
          lm["awp_ok"] is False and sum(map(sum, lm["awp"])) == 0
          and sum(map(sum, lm["all"])) == 2)


# ── 经济局分类 + 经济时间线 ─────────────────────────────────────────────────
#
# 合成数据：4 人、2 队、5 回合（不换边）。队 0 = CT，队 1 = T。
# 五回合的装备价值故意覆盖五档，并夹着手枪局、不同的胜者和半甲 / 全甲。
#
#   回合  队 0（CT）             价值    队 1（T）                  价值
#   R1    默认手枪（手枪局）      200     默认手枪（手枪局）          200
#   R2    Glock（经济）            200     Glock + 闪光（经济）       400
#   R3    Deagle + 半甲（强起）   1350     AWP（全起）               4750
#   R4    MAC-10 + 全甲 + 2 雷    2650     Glock + 闪光（经济）       400
#   R5    M4A4 + 全甲 + 2 雷 + 闪 4700     AWP + 全甲（全起）         5750
def economy_data() -> dict:
    item_names = [
        "Glock-18", "Flashbang", "Desert Eagle", "AWP", "MAC-10",
        "Smoke Grenade", "High Explosive Grenade", "M4A4",
    ]
    w = {name: i for i, name in enumerate(item_names)}

    def player(inv, armor=0, helmet=False, defuser=False, alive=True):
        return {
            "inventory": [[w[n] for n in inv]],
            "armor": [armor], "helmet": [helmet],
            "defuser": [defuser], "alive": [alive],
        }

    rows = [
        # (team0 specs, team1 specs, winner)
        ([player(["Glock-18"]), player(["Glock-18"])],
         [player(["Glock-18"]), player(["Glock-18"])], "CT"),
        ([player(["Glock-18"]), player(["Glock-18"])],
         [player(["Glock-18", "Flashbang"]), player(["Glock-18", "Flashbang"])], "T"),
        ([player(["Desert Eagle"], armor=100), player(["Desert Eagle"], armor=100)],
         [player(["AWP"]), player(["AWP"])], "CT"),
        ([player(["MAC-10", "Smoke Grenade", "High Explosive Grenade"], armor=100, helmet=True),
          player(["MAC-10", "Smoke Grenade", "High Explosive Grenade"], armor=100, helmet=True)],
         [player(["Glock-18", "Flashbang"]), player(["Glock-18", "Flashbang"])], "T"),
        ([player(["M4A4", "Smoke Grenade", "High Explosive Grenade", "Flashbang"],
                 armor=100, helmet=True),
          player(["M4A4", "Smoke Grenade", "High Explosive Grenade", "Flashbang"],
                 armor=100, helmet=True)],
         [player(["AWP"], armor=100, helmet=True), player(["AWP"], armor=100, helmet=True)], "CT"),
    ]
    rounds = []
    for i, (ct, tt, winner) in enumerate(rows):
        rounds.append({
            "id": i + 1, "winner": winner, "end_reason": "t_win",
            "teams": ["CT", "CT", "T", "T"],
            "round_seconds": [0.0, 30.0],
            "players": ct + tt,
            "events": {},
        })
    return {
        "format": "cs2.demo.v7",
        "meta": {"map": "de_test"},
        "players": [{"steamid": str(i), "name": f"P{i}"} for i in range(4)],
        "weapons": w,
        "rounds": rounds,
    }


def test_economy() -> None:
    print("\n经济局分类 / 装备价值")

    check("价目表里有 35 种可购买枪械（含 Zeus）",
          len(econ_mod.WEAPON_PRICES) == 35, str(len(econ_mod.WEAPON_PRICES)))
    check("价目表：AK-47 $2700 / AWP $4750 / M4A1-S $2900 / 全甲 $1000",
          [econ_mod.item_price(n) for n in
           ("AK-47", "AWP", "M4A1-S", "Kevlar + Helmet")] == [2700, 4750, 2900, 1000])
    check("价目表别名：CZ75-Auto / HE Grenade",
          econ_mod.item_price("CZ75-Auto") == 500
          and econ_mod.item_price("HE Grenade") == 300)
    check("刀和 C4 免费但不进 unpriced；未知物品必须留痕",
          econ_mod.item_price("M9 Bayonet") == 0
          and econ_mod.item_price("C4 Explosive") == 0
          and econ_mod.item_price("Mystery Gun") is None)

    total, items, unknown = econ_mod.loadout_value(
        ["AK-47", "M9 Bayonet", "Flashbang", "Flashbang", "Mystery Gun"],
        armor=100, helmet=True, defuser=True,
    )
    check("loadout_value：默认物品去重由库存保证，重复闪光也要照实计两次",
          total == 2700 + 200 * 2 + 1000 + 400, str(total))
    check("loadout_value：免费物品不列、未知物品进 unpriced",
          unknown == ["Mystery Gun"] and all(i["name"] != "M9 Bayonet" for i in items),
          f"{unknown} {items}")
    check("loadout_value：逐项金额之和 == 总价值",
          sum(i["price"] for i in items) == total)
    check("loadout_value：半甲 $650；无甲只计手里的默认手枪",
          econ_mod.loadout_value(["Glock-18"], armor=100)[0] == 850
          and econ_mod.loadout_value(["Glock-18"])[0] == 200)

    check("分类边界：$999 经济 / $1000 强起 / $2500 半起 / $4000 全起",
          [econ_mod.classify_equipment(v, False)
           for v in (999, 1000, 2499, 2500, 3999, 4000)]
          == ["eco", "force", "force", "half", "half", "full"])
    check("手枪局优先于金额", econ_mod.classify_equipment(9999, True) == "pistol")

    s = st.build_stats(economy_data(), smoke=False)
    e = s["economy"]
    check("build_stats 带上 economy，且本场经济可用", e["available"] is True and e["rounds"])
    check("五回合按队分类正确",
          [(r["teams"][0]["buy_type"], r["teams"][1]["buy_type"]) for r in e["rounds"]]
          == [("pistol", "pistol"), ("eco", "eco"), ("force", "full"),
              ("half", "eco"), ("full", "full")],
          str([(r["teams"][0]["buy_type"], r["teams"][1]["buy_type"]) for r in e["rounds"]]))
    check("每队每回合的人均装备价值（不是总额、不是 /5）",
          [r["teams"][0]["avg"] for r in e["rounds"]] == [200.0, 200.0, 1350.0, 2650.0, 4700.0]
          and [r["teams"][1]["avg"] for r in e["rounds"]] == [200.0, 400.0, 4750.0, 400.0, 5750.0],
          str([(r["teams"][0]["avg"], r["teams"][1]["avg"]) for r in e["rounds"]]))
    check("队伍价值 = 已知价的逐项装备之和",
          all(t["value"] == round(sum(p["value"] for p in t["players"]
                                       if p["value"] is not None), 1)
              and all(p["value"] is None or sum(i["price"] for i in p["items"]) == p["value"]
                      for p in t["players"])
              for r in e["rounds"] for t in r["teams"]))
    check("每回合两个队、每队两名选手；分类有胜场数",
          all(len(r["teams"]) == 2 and all(len(t["players"]) == 2 for t in r["teams"])
              for r in e["rounds"])
          and e["rounds"][0]["teams"][0]["won"] is True
          and e["rounds"][1]["teams"][0]["won"] is False)
    t0, t1 = e["totals"]
    check("队 0 的类型计数：手枪 1 / 经济 1 / 强起 1 / 半起 1 / 全起 1，且能数胜场",
          t0["types"] == {
              "pistol": {"rounds": 1, "wins": 1}, "eco": {"rounds": 1, "wins": 0},
              "force": {"rounds": 1, "wins": 1}, "half": {"rounds": 1, "wins": 0},
              "full": {"rounds": 1, "wins": 1},
          }, str(t0["types"]))
    check("队 1 的类型计数与胜场也对",
          t1["types"]["pistol"] == {"rounds": 1, "wins": 0}
          and t1["types"]["eco"] == {"rounds": 2, "wins": 2}
          and t1["types"]["full"] == {"rounds": 2, "wins": 0}
          and t1["types"]["force"] == {"rounds": 0, "wins": 0},
          str(t1["types"]))
    check("队均装备价值 = 每回合队伍均值的平均（队 0 = 1820）",
          t0["avg_value"] == 1820.0, str(t0["avg_value"]))
    check("阈值 / 版本 / buy_type 结构随响应发出，前端不用另写一份",
          e["thresholds"] == {"force": 1000, "half": 2500, "full": 4000}
          and e["price_version"] == "2026-12"
          and e["buy_types"] == ["pistol", "eco", "force", "half", "full"])

    legacy = st.build_stats(synthetic_data(), smoke=False)["economy"]
    check("旧数据没有 inventory：明确 unavailable，不瞎编 0 元经济",
          legacy["available"] is False and legacy["rounds"] == [] and legacy["totals"] == [])
    empty = st.build_stats({"players": [], "rounds": [], "meta": {}})["economy"]
    check("空数据有 economy 段且不抛异常", empty["available"] is False)

    # 一个没计入平均的选手：value=None、count 跟着变少（不是悄悄当 $0）。
    d = economy_data()
    d["rounds"][0]["players"][0]["alive"] = [False]
    e2 = st.build_stats(d, smoke=False)["economy"]
    r0 = e2["rounds"][0]["teams"][0]
    check("开局阵亡的选手不计入队伍人均（count=1，人均仍 = 200）",
          r0["count"] == 1 and r0["avg"] == 200.0 and r0["players"][0]["value"] is None,
          str(r0))


# ── 真实文件 ────────────────────────────────────────────────────────────────
def _find_csz() -> str | None:
    if len(sys.argv) > 1:
        return sys.argv[1]
    env = os.environ.get("CS2_CSZ")
    if env:
        return env
    for cand in sorted((_ROOT / "app" / "data" / "csz").glob("*.csz")):
        return str(cand)
    return None


def test_real(csz: str) -> None:
    from demo_extract import codec
    from app.metadata import build_metadata

    print(f"\n真实文件：{Path(csz).name}")
    data = codec.load(csz)
    s = st.build_stats(data)
    n = len(s["players"])
    print(f"  {s['rounds']} 回合 · {n} 人 · "
          f"比分 {s['teams'][0]['score']}:{s['teams'][1]['score']}")

    check("人数 == .csz 名单长度", n == len(data.get("players") or []))
    check("每回合四个数组都是定长",
          all(len(r[k]) == n for r in s["per_round"]
              for k in ("kills", "deaths", "damage", "damage_taken")))

    # ── 经济：真实文件只能在已有 inventory 列时才算得出来 ─────────────────
    econ = s["economy"]
    check("真实文件：有 inventory 时经济可用、每个回合两队都有分类",
          econ["available"] is True and len(econ["rounds"]) == s["rounds"]
          and all(len(r["teams"]) == 2
                  and all(t["buy_type"] in econ["buy_types"] for t in r["teams"])
                  for r in econ["rounds"]))
    if econ["available"]:
        check("真实文件：装备名都能在价目表里找到，没有静默漏算",
              econ["unpriced"] == [], str(econ["unpriced"][:10]))
        check("真实文件：每队五档计数之和 == 回合数（每回合必有一档）",
              all(sum(v["rounds"] for v in t["types"].values()) == s["rounds"]
                  and sum(v["wins"] for v in t["types"].values())
                  == sum(1 for r in econ["rounds"] for x in r["teams"]
                         if x["team"] == t["team"] and x["won"])
                  for t in econ["totals"]))
        check("真实文件：每队人均价值 == 该回合计入选手的平均，逐项相加 == 总值",
              all(
                  abs(t["avg"] - (sum(p["value"] for p in t["players"]
                                      if p["value"] is not None) / t["count"])) < 0.11
                  and abs(t["value"] - sum(p["value"] for p in t["players"]
                                           if p["value"] is not None)) < 0.11
                  and all(p["value"] is None
                          or sum(i["price"] for i in p["items"]) == p["value"]
                          for p in t["players"])
                  for r in econ["rounds"] for t in r["teams"] if t["count"]
              ))
        sample_types = sorted({t["buy_type"] for r in econ["rounds"] for t in r["teams"]})
        print(f"  经济：分类样例 {sample_types} · "
              f"队伍均装备价值 {[t['avg_value'] for t in econ['totals']]}")

    # ── 伤害口径：按剩余血量截断之后，这几条必须同时成立 ─────────────────
    total_deaths = sum(p["deaths"] for p in s["players"])
    total_dmg = sum(p["damage"] for p in s["players"])
    total_taken = sum(p["damage_taken"] for p in s["players"])
    raw_dmg = sum(int(d.get("hp") or 0)
                  for r in data["rounds"]
                  for d in ((r.get("events") or {}).get("damage") or [])
                  if d.get("a") != d.get("v"))
    kill_dmg = sum(int(k.get("dmg") or 0)
                   for r in data["rounds"] for k in (r.get("events") or {}).get("kills") or [])
    # 截断之后单人单回合不可能超过 100（一回合只有一条命），且必须和面板逐格一致。
    # 顺带量出「世界伤害」（a == -1，摔落 / C4）：它只进承伤、不进任何人的造成。
    bad_cells = []
    world_dmg = 0
    for rnd in data["rounds"]:
        ev = rnd.get("events") or {}
        slot = [100] * n
        r_taken = [0] * n
        for d in ev.get("damage") or []:
            a, v = d.get("a", -1), d.get("v", -1)
            if a == v or not (0 <= v < n):
                continue                       # 自伤不算；受害者不在名单里也丢掉
            hit = min(int(d.get("hp") or 0), slot[v])
            slot[v] -= hit
            r_taken[v] += hit
            if a == -1:
                world_dmg += hit               # 世界伤害：只进承伤
        for i in range(n):
            if r_taken[i] > 100:
                bad_cells.append((rnd.get("id"), s["players"][i]["name"], r_taken[i]))
    # 截断之后单人单回合**玩家造成的**承伤不可能超过 100（一回合只有一条命）
    check("每回合每个人的承伤 ≤ 100 —— 「承伤 443」的护栏", not bad_cells,
          f"{bad_cells[:5]}")
    check(f"截断确实压低了名义伤害（{total_dmg} < {raw_dmg} = 原样累加）",
          total_dmg < raw_dmg, f"panel={total_dmg} raw={raw_dmg}")
    check(f"kills[].dmg 过不了这个下界（{kill_dmg} < {100 * total_deaths}）—— "
          "所以它不能当总伤害", kill_dmg < 100 * total_deaths,
          "如果这一条 FAIL，说明这份 demo 的数据集变了，stats.py 的口径要重新论证")
    # 截断是对称的：「造成之和」+「世界伤害」==「承受之和」（自伤两边都不进）。
    # 注意别写「总数 ≈ 100 × 击杀数」—— 受伤但没死的人也计入承伤，
    # 所以总和天然会超过 100 × 击杀数（mirage R0：5 次击杀、605 承伤）。
    check(f"造成之和 + 世界伤害({world_dmg}) == 承受之和（截断后守恒）",
          total_dmg + world_dmg == total_taken,
          f"{total_dmg} + {world_dmg} vs {total_taken}")

    # ── 和另一份实现（app/metadata.py 的记分板）对拍 ──────────────────────
    md = build_metadata(data, filename=Path(csz).name)
    sb = {p["steamid"]: p for p in json.loads(md["scoreboard_json"])}
    bad = []
    for p in s["players"]:
        ref = sb.get(p["steamid"])
        if ref is None:
            bad.append(f"{p['name']}: 记分板里没有")
            continue
        for mine, theirs, label in ((p["kills"], ref["kills"], "K"),
                                    (p["deaths"], ref["deaths"], "D"),
                                    (p["assists"], ref["assists"], "A"),
                                    (p["headshots"], ref["hs"], "HS"),
                                    (p["team"], ref["team"], "队伍")):
            if mine != theirs:
                bad.append(f"{p['name']} {label}: {mine} != {theirs}")
    check("K / D / A / 爆头 / 队伍 和库里的记分板逐项相同", not bad, "; ".join(bad[:6]))

    check("比分和记分板一致",
          [t["score"] for t in s["teams"]] == [md["team_a_score"], md["team_b_score"]],
          f"{[t['score'] for t in s['teams']]} vs "
          f"{[md['team_a_score'], md['team_b_score']]}")

    # ── 新指标：结构性的恒等式（不需要另一份实现就能验）─────────────────
    #
    # 这几条是"数错了立刻能看出来"的那一类：一回合只有一个首杀 / 一个首死；
    # 侧背身是同一件事的两个计数器（A 的击杀 == B 的被击杀）；每场对枪恰好一个
    # 先手；穿烟 / 侧背身都是击杀的子集。
    players = s["players"]
    rounds_n = s["rounds"]
    check("首杀合计 == 回合数 == 首死合计",
          sum(p["first_kills"] for p in players) == rounds_n
          == sum(p["first_deaths"] for p in players),
          f"{sum(p['first_kills'] for p in players)} / "
          f"{sum(p['first_deaths'] for p in players)} / {rounds_n}")
    check("侧背身击杀之和 == 侧背身被击杀之和",
          sum(p["side_kills"] for p in players) == sum(p["side_deaths"] for p in players),
          f"{sum(p['side_kills'] for p in players)} vs "
          f"{sum(p['side_deaths'] for p in players)}")
    check("每场对枪恰好一个先手（openers × 2 == duels 之和 + 缺数据的那几场）",
          2 * sum(p["openers"] for p in players) <= sum(p["duels"] for p in players),
          f"{sum(p['openers'] for p in players)} vs {sum(p['duels'] for p in players)}")
    check("对枪击杀 <= 击杀、对枪死亡 <= 死亡（自杀 / 队友 / 回合外被排掉）",
          all(p["enemy_kills"] <= p["kills"] and p["enemy_deaths"] <= p["deaths"]
              for p in players))
    check("侧背身 / 穿烟都是击杀的子集",
          all(p["side_kills"] <= p["enemy_kills"] and p["smoke_kills"] <= p["enemy_kills"]
              and p["side_deaths"] <= p["enemy_deaths"] for p in players))
    matchups = s["matchups"]
    all_m, first_m, awp_m = (matchups[k] for k in st.MATCHUP_MODES)
    check("真实文件：全部对位的每行之和 == enemy_kills、每列之和 == enemy_deaths",
          [sum(all_m[i]) for i in range(n)] == [p["enemy_kills"] for p in players]
          and [sum(all_m[i][j] for i in range(n)) for j in range(n)]
          == [p["enemy_deaths"] for p in players],
          f"{sum(map(sum, all_m))} 次对位击杀")
    check("真实文件：首杀对位的每行 / 每列之和 == first_kills / first_deaths",
          [sum(first_m[i]) for i in range(n)] == [p["first_kills"] for p in players]
          and [sum(first_m[i][j] for i in range(n)) for j in range(n)]
          == [p["first_deaths"] for p in players],
          f"{sum(map(sum, first_m))} 次首杀")
    check("真实文件：对位只落在两队交叉格（同队 / 对角线都是 0）",
          all(all_m[a][v] == first_m[a][v] == awp_m[a][v] == 0
              for a in range(n) for v in range(n)
              if players[a]["team"] == players[v]["team"]),
          str([(players[a]["name"], players[v]["name"])
               for a in range(n) for v in range(n)
               if players[a]["team"] == players[v]["team"] and all_m[a][v]]))
    awp_ids = {idx for name, idx in (data.get("weapons") or {}).items()
               if str(name).strip().lower() == "awp"}
    expected_awp = sum(1 for rnd in data["rounds"]
                       for kill in st.duel_kills(rnd, n) if kill.get("w") in awp_ids)
    check("真实文件：AWP 对位只认武器名清单里的 AWP，且是全部对位的子集",
          matchups["awp_ok"] is True and sum(map(sum, awp_m)) == expected_awp
          and all(awp_m[a][v] <= all_m[a][v] for a in range(n) for v in range(n)),
          f"awp={sum(map(sum, awp_m))} expected={expected_awp}")
    check("穿烟判定可用（有地图几何 / numba）", s["smoke_ok"] is True)
    check("比例字段和分子分母对得上",
          all(
              (p["opener_pct"] == (round(100.0 * p["openers"] / p["duels"], 1)
                                   if p["duels"] else 0.0))
              and (p["side_kill_pct"] == (round(100.0 * p["side_kills"] / p["enemy_kills"], 1)
                                          if p["enemy_kills"] else 0.0))
              and (p["side_death_pct"] == (round(100.0 * p["side_deaths"] / p["enemy_deaths"], 1)
                                           if p["enemy_deaths"] else 0.0))
              for p in players))
    for key in st.EXTRA_KEYS:
        check(f"每回合的 {key} 之和 == 合计",
              [sum(r[key][i] for r in s["per_round"]) for i in range(n)]
              == [p[key] for p in players])
    side_pct = (100.0 * sum(p["side_kills"] for p in players)
                / max(1, sum(p["enemy_kills"] for p in players)))
    smoke_pct = (100.0 * sum(p["smoke_kills"] for p in players)
                 / max(1, sum(p["enemy_kills"] for p in players)))
    open_pct = (100.0 * sum(p["openers"] for p in players)
                / max(1, sum(p["duels"] for p in players)))
    print(f"  新指标：侧背身 {side_pct:.1f}% · 穿烟 {smoke_pct:.1f}% · "
          f"先手开枪 {open_pct:.1f}% · 本场 {s['ms']:.0f} ms")

    # 库里的记分板现在和面板共用「实际扣血」口径。两边必须逐人相等，否则
    # 玩家页顶部与详情、玩家索引和回放页会给出两个 ADR。
    lib_dmg = sum(p["adr_damage"] for p in sb.values())
    mismatched = [(p["name"], sb[p["steamid"]]["adr_damage"], p["damage"])
                  for p in players if sb[p["steamid"]]["adr_damage"] != p["damage"]]
    check("库里的记分板伤害和面板逐人相同", lib_dmg == total_dmg and not mismatched,
          f"lib={lib_dmg} vs panel={total_dmg}; {mismatched[:3]}")
    print(f"  伤害口径：面板（截断后）{total_dmg} / 原样累加 {raw_dmg} "
          f"（{total_dmg / raw_dmg:.2f}×） / 库里 {lib_dmg} "
          f"（{lib_dmg / total_dmg:.2f}×）")

    # ── 路由 ──────────────────────────────────────────────────────────────
    from visualizer import server as vis

    app = vis.create_app(maps_dir=None)
    client = app.test_client()
    check("没有会话时 /api/stats 返回 400", client.get("/api/stats").status_code == 400)

    with vis._lock:
        vis._clear_session()
        vis._session.update({"data": data, "source": Path(csz).name,
                             "csz_path": None, "maps_dir": None})
    try:
        res = client.get("/api/stats")
        payload = res.get_json()
        check("/api/stats 返回 200", res.status_code == 200, f"{res.status_code}")
        check("载荷里的合计和 build_stats 一致",
              payload["players"] == s["players"] and payload["per_round"] == s["per_round"])
        check("载荷里带上是哪一场", payload["source"] == Path(csz).name)
        check("结果缓存在会话里（第二次不再重算）",
              vis._session.get("stats") is not None
              and client.get("/api/stats").get_json()["players"] == s["players"])
        check("响应不许缓存", res.headers.get("Cache-Control") == "no-store",
              f"{res.headers.get('Cache-Control')}")
    finally:
        with vis._lock:
            vis._clear_session()


def test_assist_team_rule() -> None:
    """助攻只算敌人：队友误伤、再由对面补掉，事件里有 assister 也不计。"""
    print("\n助攻口径：只算敌人")
    data = extras_data()
    data["rounds"][0]["events"]["kills"].extend([
        # 3(T) 杀 1(CT)，4 号没有；assister 0 是 CT（和受害者同队）→ 不算
        {"t": 100, "a": 3, "v": 1, "as": 0, "w": 1, "hs": False, "dmg": 100},
        # assister 2 是 T（受害者的敌人）→ 算
        {"t": 101, "a": 3, "v": 1, "as": 2, "w": 1, "hs": False, "dmg": 100},
    ])
    s = st.build_stats(data, smoke=False)
    p = {x["name"]: x for x in s["players"]}
    check("队友误伤的 assister 不算助攻", p["P0"]["assists"] == 0,
          str(p["P0"]["assists"]))
    check("敌人的 assister 才算助攻", p["P2"]["assists"] == 1,
          str(p["P2"]["assists"]))


def main() -> int:
    test_synthetic()
    test_sides()
    test_scoreboard()
    test_warmup()
    test_extras()
    test_matchups()
    test_assist_team_rule()
    test_economy()
    csz = _find_csz()
    if not csz or not Path(csz).exists():
        print("\nSKIP: 没有 .csz（传一个路径或设 CS2_CSZ）—— 只跑了合成用例")
    else:
        test_real(csz)

    print(f"\n{PASSED} passed, {len(FAILED)} failed" + (f": {FAILED}" if FAILED else ""))
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
