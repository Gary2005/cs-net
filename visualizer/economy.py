"""经济局分类与经济时间线：按**回合开局的装备价值**给队伍分档。

数据从哪来
-----------
只读 ``.csz`` 里已经有的逐 tick 玩家列：``inventory``（物品索引）、
``armor`` / ``helmet`` / ``defuser`` 和 ``alive``。不需要重新提取 demo，也不
依赖购买事件 —— 这样以前提取好的文件也能直接看经济。

在 ``round_freeze_end`` 那一帧（本回合第一个采样点）把每名存活选手的
``inventory`` 按 ``data["weapons"]`` 还原成名字，再加盔甲、拆弹器，按下面的
CS2 价目表求和。默认手枪也是当前持有装备的一部分，所以 ECO 不是 ``$0``：
只有默认手枪时是 ``$200``，带半甲是 ``$850``。

分类口径
--------
沿用 pr1maly 的五档名称和门槛，但量的是**队伍开局人均装备价值**，不是
单个选手本回合花了多少钱（``.csz`` 里没有 ``item_purchase`` 事件，不能拿
消费额冒充装备价值）。每个队的五名选手（开局存活的）取平均后：

    < $1,000          ECO
    $1,000–$2,499     FORCE BUY
    $2,500–$3,999     HALF BUY
    >= $4,000         FULL BUY

每个半场第一局单独记 ``PISTOL``；加时没有手枪局（和 ``pistol_rounds`` 的
口径一致）。阈值与名称都只在 :data:`BUY_TYPES` / :data:`THRESHOLDS` 里定义，
前端从响应里读取，不在 JS 里另抄一份。

价目表是用户提供的 **CS2 截至 2026-12 的局内购买价**，不是皮肤市场价格。
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence


#: 价目表对应的游戏数据版本（只用于界面脚注，不是 demo 的版本）。
PRICE_VERSION = "2026-12"

#: 五档的稳定 id。顺序也决定前端图例 / 分类条的顺序。
BUY_TYPES: tuple[str, ...] = ("pistol", "eco", "force", "half", "full")

#: 与 pr1maly 相同的花费门槛，但这里是**队伍开局人均装备价值**的分界。
THRESHOLDS: dict[str, int] = {"force": 1000, "half": 2500, "full": 4000}


#: 可购买枪械 + Zeus x27。名字照 CS2 的显示名（也就是 demo_extract 的
#: ``data["weapons"]`` 里的名字）。刀和 C4 不计价，由 :func:`is_free_item` 认。
WEAPON_PRICES: dict[str, int] = {
    # 手枪
    "Glock-18": 200,
    "USP-S": 200,
    "P2000": 200,
    "Dual Berettas": 300,
    "P250": 300,
    "Tec-9": 500,
    "Five-SeveN": 500,
    "CZ75 Auto": 500,
    "R8 Revolver": 600,
    "Desert Eagle": 700,
    # 冲锋枪
    "MAC-10": 1050,
    "MP9": 1250,
    "MP7": 1400,
    "MP5-SD": 1400,
    "UMP-45": 1200,
    "P90": 2350,
    "PP-Bizon": 1300,
    # 步枪
    "Galil AR": 1800,
    "FAMAS": 1950,
    "AK-47": 2700,
    "M4A4": 2900,
    "M4A1-S": 2900,
    "SG 553": 3000,
    "AUG": 3300,
    # 狙击枪
    "SSG 08": 1700,
    "AWP": 4750,
    "G3SG1": 5000,
    "SCAR-20": 5000,
    # 霰弹枪
    "Nova": 1050,
    "Sawed-Off": 1100,
    "MAG-7": 1300,
    "XM1014": 2000,
    # 机枪
    "Negev": 1700,
    "M249": 5200,
    # 电击枪
    "Zeus x27": 200,
}

#: 护甲 / 拆弹器 / 投掷物。护甲不是 inventory 里的物品，而是玩家列里的
#: ``armor`` / ``helmet`` / ``defuser`` 三个字段；这里放价格是为了同一个价目表。
GEAR_PRICES: dict[str, int] = {
    "Kevlar Vest": 650,
    "Kevlar + Helmet": 1000,
    "Defuse Kit": 400,
    "Flashbang": 200,
    "High Explosive Grenade": 300,
    "Smoke Grenade": 300,
    "Molotov": 400,
    "Incendiary Grenade": 500,
    "Decoy Grenade": 50,
}

#: 所有会进入装备价值求和的条目。枪械表 + 装备表，名字不重叠。
ITEM_PRICES: dict[str, int] = {**WEAPON_PRICES, **GEAR_PRICES}

#: 用户给的价目表里有、而 demo_extract 统一后的名字里可能不同的写法。
_ITEM_ALIASES: dict[str, str] = {
    "CZ75-Auto": "CZ75 Auto",
    "HE Grenade": "High Explosive Grenade",
    "Flashbang Grenade": "Flashbang",
}

#: 免费的玩法物品（不是皮肤）：C4 从来不能购买；所有刀的皮肤也都不改局内
#: 购买价，装备估值时按 $0 计。``Bayonet`` / ``Karambit`` 等有些名字里没有
#: "knife" 这个词，所以单列。
_FREE_NAMES = {"C4 Explosive", "World", "Knife"}
_KNIFE_WORDS = (
    "knife", "bayonet", "karambit", "daggers", "talon", "stiletto", "bowie",
    "falchion", "navaja", "nomad", "paracord", "skeleton", "ursus", "kukri",
    "classic", "wraps",
)


def canonical_item_name(name: str) -> str:
    """把别称收成 :data:`ITEM_PRICES` 里的键；不在别名表里就原样返回。"""
    s = str(name or "").strip()
    return _ITEM_ALIASES.get(s, s)


def is_free_item(name: str) -> bool:
    """是不是不该计入装备价值的玩法物品（刀 / C4 / 世界）。

    只认物品名字，不认皮肤名：库存里的刀是 ``M9 Bayonet``、``Karambit``
    之类的显示名。未识别的普通物品**不算免费**，会进 ``unpriced`` 提醒；
    这里故意不用 "不在价目表里就是 0" 的默认值，否则新物品 / 错名字会静默
    少算钱。
    """
    s = str(name or "").strip()
    if s in _FREE_NAMES:
        return True
    low = s.lower()
    return any(word in low for word in _KNIFE_WORDS)


def item_price(name: str) -> int | None:
    """物品单价；不是已定价的玩法物品时返回 ``None``。

    刀 / C4 返回 ``0``（已知免费），未知名字返回 ``None``（调用方要记进
    ``unpriced``）。这两个不能混，否则名字变了会悄悄少算装备值。
    """
    canonical = canonical_item_name(name)
    if canonical in ITEM_PRICES:
        return ITEM_PRICES[canonical]
    if is_free_item(name):
        return 0
    return None


def classify_equipment(avg_value: float, is_pistol: bool) -> str:
    """按队伍开局人均装备价值分档；手枪局优先于金额。"""
    if is_pistol:
        return "pistol"
    if avg_value >= THRESHOLDS["full"]:
        return "full"
    if avg_value >= THRESHOLDS["half"]:
        return "half"
    if avg_value >= THRESHOLDS["force"]:
        return "force"
    return "eco"


def loadout_value(
    item_names: Iterable[str],
    *,
    armor: float = 0,
    helmet: bool = False,
    defuser: bool = False,
) -> tuple[int, list[dict[str, Any]], list[str]]:
    """一名选手的开局装备价值与逐项清单。

    Returns ``(total, items, unpriced)``。``items`` 只放价格 > 0 的项
    （按价格降序），刀 / C4 这种 $0 不列；``unpriced`` 是价目表没有的名字。
    默认手枪如果出现在 inventory 里会计 $200 —— 装备价值本来就把当期持有
    的默认武器算进去，ECO 的判断也是按这个总价值来的。
    """
    total = 0
    items: list[dict[str, Any]] = []
    unpriced: list[str] = []

    for raw in item_names:
        name = canonical_item_name(str(raw))
        price = item_price(name)
        if price is None:
            if name not in unpriced:
                unpriced.append(name)
            continue
        if price > 0:
            total += price
            items.append({"name": name, "price": price})
        # 免费物品（刀 / C4）不列进明细；它们对价值没有贡献，列出来只会挤占位置。

    # 护甲是玩家列，不在 inventory 里。有头盔就是全甲（$1000）；有甲没头盔是
    # 半甲（$650）。两者只算一个，别把头盔再单独加一次钱。
    if helmet:
        total += ITEM_PRICES["Kevlar + Helmet"]
        items.append({"name": "Kevlar + Helmet", "price": ITEM_PRICES["Kevlar + Helmet"]})
    elif armor and float(armor) > 0:
        total += ITEM_PRICES["Kevlar Vest"]
        items.append({"name": "Kevlar Vest", "price": ITEM_PRICES["Kevlar Vest"]})
    if defuser:
        total += ITEM_PRICES["Defuse Kit"]
        items.append({"name": "Defuse Kit", "price": ITEM_PRICES["Defuse Kit"]})

    items.sort(key=lambda it: (-int(it["price"]), str(it["name"])))
    return total, items, unpriced


def _first(value: Any) -> Any:
    """取数组第 0 项；没有数组 / 空数组 → None。"""
    if value is None:
        return None
    try:
        if len(value) == 0:
            return None
        return value[0]
    except (TypeError, IndexError, KeyError):
        return None


def _weapon_names(weapons: Any) -> dict[int, str]:
    """``data["weapons"]``（名字 → 索引）→ 索引 → 名字。"""
    out: dict[int, str] = {}
    if isinstance(weapons, Mapping):
        for name, idx in weapons.items():
            try:
                out[int(idx)] = str(name)
            except (TypeError, ValueError):
                continue
    elif isinstance(weapons, Sequence) and not isinstance(weapons, (str, bytes)):
        for idx, name in enumerate(weapons):
            out[idx] = str(name)
    return out


def build_economy(
    rounds: list[dict],
    n: int,
    groups: list[list[int]],
    pistol_set: set[int],
    weapons: Any = None,
) -> dict[str, Any]:
    """给 ``build_stats`` 产出的 ``economy`` 段。

    结构（前端直接读这一份，不用重新算）：::

        {
          "available": true,
          "basis": "equipment_value",
          "price_version": "2026-12",
          "thresholds": {"force": 1000, "half": 2500, "full": 4000},
          "rounds": [
            {"idx": 0, "teams": [
              {"team": 0, "side": "CT", "value": 3500, "avg": 700.0,
               "count": 5, "buy_type": "pistol", "won": true,
               "players": [{"idx": 0, "value": 850.0, "items": [...]}, ...]},
              ...
            ]}
          ],
          "totals": [
            {"team": 0, "avg_value": 4123.4,
             "types": {"pistol": {"rounds": 2, "wins": 1}, ...}},
          ],
          "unpriced": [],
        }

    ``avg`` / ``avg_value`` 都是**每人**的平均装备价值：把队内开局有效选手的
    装备价值求和再除以有效人数（不是除以 5，也不是队伍总额）。
    """
    names_by_idx = _weapon_names(weapons)
    team_of = [-1] * n
    for gi, group in enumerate(groups[:2]):
        for i in group:
            if 0 <= i < n:
                team_of[i] = gi

    rounds_out: list[dict[str, Any]] = []
    unpriced: set[str] = set()
    any_valid = False

    for ri, rnd in enumerate(rounds):
        players = rnd.get("players") or []
        round_teams: list[dict[str, Any]] = []
        for gi, group in enumerate(groups[:2]):
            # 先读每名选手：没有 inventory 列（老数据 / --no-inventory / 合成
            # 夹具）时这一行不参与平均，界面也能知道是「这份数据没有」。
            pout: list[dict[str, Any]] = []
            values: list[float] = []
            for i in group:
                pl = players[i] if 0 <= i < len(players) and isinstance(players[i], dict) else {}
                inv = pl.get("inventory")
                inv0 = _first(inv)
                if inv0 is None:
                    pout.append({"idx": i, "value": None, "items": []})
                    continue
                try:
                    alive0 = _first(pl.get("alive"))
                    alive = True if alive0 is None else bool(alive0)
                except (TypeError, ValueError):
                    alive = True
                if not alive:
                    pout.append({"idx": i, "value": None, "items": []})
                    continue

                try:
                    ids = list(inv[0])
                except (TypeError, IndexError):
                    ids = []
                item_names = [names_by_idx.get(int(w), f"#{w}") for w in ids]
                val, items, unknown = loadout_value(
                    item_names,
                    armor=float(_first(pl.get("armor")) or 0),
                    helmet=bool(_first(pl.get("helmet"))),
                    defuser=bool(_first(pl.get("defuser"))),
                )
                unpriced.update(unknown)
                values.append(float(val))
                any_valid = True
                pout.append({"idx": i, "value": round(val, 1), "items": items})

            side = ""
            teams = rnd.get("teams") or []
            if group and 0 <= group[0] < len(teams):
                side = str(teams[group[0]] or "").upper()
            winner = str(rnd.get("winner") or "").strip().upper()
            if values:
                avg = sum(values) / len(values)
                buy_type = classify_equipment(avg, ri in pistol_set)
            else:
                avg = 0.0
                buy_type = None
            round_teams.append({
                "team": gi,
                "side": side,
                "value": round(sum(values), 1) if values else 0.0,
                "avg": round(avg, 1),
                "count": len(values),
                "buy_type": buy_type,
                "won": bool(side and winner and side == winner),
                "players": pout,
            })
        rounds_out.append({"idx": ri, "teams": round_teams})

    totals: list[dict[str, Any]] = []
    for gi in range(len(groups[:2])):
        team_rounds = [
            next((t for t in rr["teams"] if t["team"] == gi), None)
            for rr in rounds_out
        ]
        team_rounds = [t for t in team_rounds if t is not None and t["buy_type"]]
        types: dict[str, dict[str, int]] = {
            key: {"rounds": 0, "wins": 0} for key in BUY_TYPES
        }
        for tr in team_rounds:
            bucket = types[tr["buy_type"]]
            bucket["rounds"] += 1
            if tr["won"]:
                bucket["wins"] += 1
        totals.append({
            "team": gi,
            "avg_value": round(
                sum(tr["avg"] for tr in team_rounds) / len(team_rounds), 1
            ) if team_rounds else 0.0,
            "types": types,
        })

    return {
        "available": any_valid,
        "basis": "equipment_value",
        "price_version": PRICE_VERSION,
        "thresholds": dict(THRESHOLDS),
        "buy_types": list(BUY_TYPES),
        "rounds": rounds_out if any_valid else [],
        "totals": totals if any_valid else [],
        "unpriced": sorted(unpriced),
    }
