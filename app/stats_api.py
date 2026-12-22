"""玩家页的两份统计：**传统数据**和 **AI 数据**（每场明细 + 跨场合计）。

为什么要单独一个 blueprint
--------------------------
玩家页看的是"这个人**所有比赛**的平均"：一个选手在库里可能出现在 4 场比赛里，
每场 17~24 个回合。这些数必须跨文件算，而 `app/api.py` 是库的元数据接口
（只读 SQLite），不适合塞一个会解码 `.csz`、会跑模型的端点进来。

三层缓存，代价逐层下降
----------------------
1. **传统统计**（`app/data/stats/<demo_key>.json`）：解码一次 `.csz` + 扫事件
   （含"穿烟"要建地图几何），第一场 5~10 s，之后每场几十毫秒。键是 `.csz` 的
   size+mtime（和 AI 缓存同一套 `service.demo_key`），重新提取就换文件、自动失效。
2. **AI 统计**（`app/data/ai/<demo>/<model>_s16_match.json`）：一场比赛每个回合各
   跑一次模型，冷启动是**几分钟**；有了回合缓存之后 ≈ 读 N 个 JSON。这一层由
   `app/ai/stats.py` 管，这里只是按 SteamID 取自己那一行。
3. 两个端点都支持 `?progress=1`（NDJSON），页面拿它画进度条 —— 冷启动那几分钟
   不能只让用户看一个转圈。

为什么不在库入库时就算好
------------------------
入库（`app/ingest.py`）只解元数据和记分板，不碰逐 tick 的数据；把"传统统计"
塞进去会让每份 demo 的入库时间翻倍，而绝大多数时候没人看统计。AI 那一侧更
不可能：它依赖当前权重（`PINNED_WEIGHTS`），重训一次就要全部重算。
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Optional

from flask import Blueprint, jsonify, request

from . import config, db

bp = Blueprint("stats", __name__)

#: 传统统计缓存文件的格式版本（改了 `build_stats` 的字段就 +1）。
#: 2: 热身击杀不再算进第一回合（平台录了热身的 demo，K/D 会变）。
#: 3: 两个回合之间的有效交火计入上一回合；自杀不再算击杀。
#: 4: 队友误伤、再由对面补掉的"助攻"不再计入（和游戏记分板一致）。
#: 5: 增加双边影响力（CT / T）与手枪局的分桶；旧缓存没有这两块，必须重算。
#: 6: 增加 KAST / 多杀 / 残局 / 补枪 / 评分（Rating、Impact）。
#: 7: 增加按选手两两对齐的击杀对位矩阵（全部 / 首杀 / AWP）。
TRAD_VERSION = 7

#: 跨场求和时直接相加的字段（比例和派生值最后重算）。
TRAD_SUM = (
    "kills", "deaths", "assists", "headshots", "damage", "damage_taken",
    "rounds", "enemy_kills", "enemy_deaths", "duels",
    "first_kills", "first_deaths", "openers",
    "side_kills", "side_deaths", "smoke_kills",
    # KAST / 多杀 / 残局 / 补枪都是"数回合 / 数事件"，加起来才有意义
    "kast_num", "kast_rounds",
    "multi_kills", "multi_2", "multi_3", "multi_4", "multi_5",
    "clutch_wins", "clutch_tries", "trades",
)


def _log(msg: str) -> None:
    print(f"[stats] {msg}", flush=True)


# ═══════════════════════════════════════════════════════════════════════════
# 磁盘缓存（一场比赛一份）
# ═══════════════════════════════════════════════════════════════════════════


def trad_cache_root() -> Path:
    # 路径只在 `config` 里定义一份：设置页的存储管理要数这个目录，两处各拼一次
    # 迟早会漂（改了目录名就会有一边数的是空文件夹）。
    return config.trad_stats_dir()


def _demo_key(csz_path: str | Path | None) -> str:
    """和 AI 缓存同一套键（`.csz` 的 size+mtime，重新提取即失效）。

    键的实现在 `app.ai.cache`（`service` 只是把它 re-export 出来）。这里必须走
    `cache` 而不是 `service`：玩家页一打开会问"还有几场没算传统统计"，那个查询
    只 stat 文件 + 读 JSON，不该为了一个 `demo_key` 把 torch 拖进来（`analysis`
    的批量状态接口也走这条路）。
    """
    from .ai.cache import demo_key

    return demo_key(csz_path, {})


def _read(path: Path) -> Optional[dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(payload, dict) or payload.get("version") != TRAD_VERSION:
        return None
    if not payload.get("ok"):
        return None
    return payload


def _write(path: Path, payload: dict) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                       encoding="utf-8")
        os.replace(tmp, path)
    except OSError as exc:  # 缓存写不进去不该让统计失败
        _log(f"缓存写入失败（不影响本次结果）：{exc}")


def trad_cache_path(csz_path: str | Path) -> Path:
    """一场比赛的传统统计缓存（`app/data/stats/<key>.json`）。"""
    return trad_cache_root() / f"{_demo_key(csz_path)}.json"


def trad_cached(csz_path: str | Path | None) -> bool:
    """这一场的传统统计缓存已经在磁盘上了吗（版本 / `ok` 都要对得上）。

    只读文件、不解码 `.csz`：玩家页的「一键分析」靠它决定还有哪几场要算，
    那个查询不能把 `visualizer.stats`（numpy / 地图几何）拖进页面启动路径。
    """
    if not csz_path:
        return False
    try:
        return _read(trad_cache_path(csz_path)) is not None
    except OSError:
        return False


def demo_trad_stats(
    csz_path: str | Path, *, refresh: bool = False, progress=None,
    demo_id: Optional[int] = None,
) -> dict:
    """一场比赛的传统统计（`visualizer.stats.build_stats` 的结果 + 磁盘缓存）。

    解码器（`demo_extract`）和统计栈（`numpy` / `visualizer.stats`）只在**真的要
    算**的时候才导进来：缓存命中的玩家页一次也不该碰它们（那是 90 ms 级的
    import，而命中只需要读一个 15 KB 的 JSON）。

    Raises:
        OSError: `.csz` 不见了 / 读不了
        Exception: `build_stats` 自己抛的（数据坏了）
    """
    path = trad_cache_path(csz_path)
    if not refresh:
        hit = _read(path)
        if hit is not None:
            hit["cached"] = True
            if demo_id is not None:
                db.sync_scoreboard_damage(demo_id, hit.get("players") or [])
            return hit
    from demo_extract import codec
    from visualizer.stats import build_stats

    if progress:
        progress(0.05, "解码 .csz…")
    data = codec.load(str(csz_path))
    if progress:
        progress(0.6, "统计击杀 / 伤害 / 站位…")
    payload = dict(build_stats(data))
    payload.update({"ok": True, "version": TRAD_VERSION,
                    "demo": _demo_key(csz_path), "cached": False})
    _write(path, payload)
    if demo_id is not None:
        # 旧库的 scoreboard 仍可能存着「只看致命一击」的旧 ADR；传统统计一算好
        # 就把它修回与详情相同的「实际扣血」口径，后续玩家索引也不再读到旧值。
        db.sync_scoreboard_damage(demo_id, payload.get("players") or [])
    return payload


# ═══════════════════════════════════════════════════════════════════════════
# 传统统计的跨场合计
# ═══════════════════════════════════════════════════════════════════════════


def _pct(num: float, den: float) -> float:
    return round(num * 100.0 / den, 1) if den else 0.0


#: 双边影响力 / 手枪局桶里直接相加的字段；比例最后重算（先加再除，不是平均的平均）。
_BLOCK_SUM = ("rounds", "wins", "kills", "deaths", "damage")


def _block_zero() -> dict[str, float]:
    return {key: 0.0 for key in _BLOCK_SUM}


def _block_out(acc: dict[str, float]) -> dict:
    rounds = acc["rounds"]
    wins = acc["wins"]
    kills = acc["kills"]
    deaths = acc["deaths"]
    return {
        "rounds": int(rounds),
        "wins": int(wins),
        "win_pct": _pct(wins, rounds),
        "kills": int(kills),
        "deaths": int(deaths),
        "damage": int(acc["damage"]),
        "kd": round(kills / deaths, 2) if deaths else float(kills),
        "kpr": round(kills / rounds, 2) if rounds else 0.0,
        "adr": round(acc["damage"] / rounds, 1) if rounds else 0.0,
        "survival_pct": _pct(rounds - deaths, rounds),
    }


def sum_trad(rows: list[dict]) -> dict:
    """多场的选手行 → 合计（先加再除，不是平均的平均）。

    `rows` 是 `build_stats()["players"]` 里的那些行（每场一行，同一个选手）。
    双边影响力 / 手枪局也是先加再除：只打了两回合 T 方的一场，和一个整半场 T 方
    叠加时不能各自先算出一个百分比再平均。
    """
    acc: dict[str, float] = {k: 0.0 for k in TRAD_SUM}
    sides = {side: _block_zero() for side in ("CT", "T")}
    pistol = _block_zero()
    for row in rows:
        for key in TRAD_SUM:
            acc[key] += float(row.get(key) or 0.0)
        for side, block in (row.get("sides") or {}).items():
            if side not in sides or not isinstance(block, dict):
                continue
            for key in _BLOCK_SUM:
                sides[side][key] += float(block.get(key) or 0.0)
        block = row.get("pistol") or {}
        if isinstance(block, dict):
            for key in _BLOCK_SUM:
                pistol[key] += float(block.get(key) or 0.0)
    kills, deaths = acc["kills"], acc["deaths"]
    rounds = acc["rounds"]
    ek, ed = acc["enemy_kills"], acc["enemy_deaths"]

    # 评分必须用**没四舍五入**的比率：公式里 KPR 差 0.01 就是 0.004 分，
    # 拿两位小数当输入会让一串人的分数互相压线。
    kpr = kills / rounds if rounds else 0.0
    dpr = deaths / rounds if rounds else 0.0
    apr = acc["assists"] / rounds if rounds else 0.0
    adr = acc["damage"] / rounds if rounds else 0.0
    kast_pct = _pct(acc["kast_num"], acc["kast_rounds"])
    # 公式只有纯算术，单独放在 visualizer/rating.py：这条路径命中缓存时不该
    # import numpy（`visualizer/stats.py` 会把它拖进来），所以不能从那里拿。
    from visualizer.rating import impact as impact_of, rating as rating_of

    impact_value = impact_of(kpr, apr)

    out = {key: int(val) for key, val in acc.items()}
    out.update({
        "matches": len(rows),
        "kd": round(kills / deaths, 2) if deaths else float(kills),
        "kpr": round(kpr, 2),
        "adr": round(adr, 1),
        "hs_pct": _pct(acc["headshots"], kills),
        "opener_pct": _pct(acc["openers"], ek + ed),
        "side_kill_pct": _pct(acc["side_kills"], ek),
        "side_death_pct": _pct(acc["side_deaths"], ed),
        "smoke_kill_pct": _pct(acc["smoke_kills"], ek),
        "kast_pct": kast_pct,
        "clutch_pct": _pct(acc["clutch_wins"], acc["clutch_tries"]),
        "trade_pct": _pct(acc["trades"], deaths),
        "impact": round(impact_value, 2),
        "rating": round(rating_of(kast_pct, kpr, dpr, impact_value, adr), 2),
        "sides": {side: _block_out(block) for side, block in sides.items()},
        "pistol": _block_out(pistol),
    })
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 端点
# ═══════════════════════════════════════════════════════════════════════════


def _wants_stream() -> bool:
    return request.args.get("progress") in ("1", "true", "yes")


def _match_label(demo: dict) -> str:
    return str(demo.get("display_name") or demo.get("filename") or f"#{demo['id']}")


def _no_extract_msg(demo: dict) -> str:
    """缺少提取文件时的原因；库里记过失败原因的，一起带上。

    `.csz` 是内部格式，页面上写「没有提取文件」就够了；`error_msg` 里有
    「源文件不存在」/「已中断」这类更具体的原因，有就接在括号里。
    """
    msg = "这场比赛没有提取文件"
    detail = str(demo.get("error_msg") or "").strip()
    return f"{msg}（{detail}）" if detail else msg


def _fail(matches: list[dict], errors: list[dict], base: dict, msg: str) -> None:
    """一场算不出来：原因写进**这一场**那一条，同时留一份在 `errors` 里。

    两处都要写。页面上的每场明细读的是 `matches[i].error` —— 只放进 `errors`
    的话，那一行只能落到「这一场没有这位选手的数据」的兜底文案（#25 就是
    这么来的）。`errors` 那份是给调用方按 demo_id 索引的扁平清单。
    """
    errors.append({**base, "error": msg})
    matches.append({**base, "error": msg, "stats": None})


def _player_label(demos: list[dict], steamid: str) -> str:
    """选手名（库里第一场就带着）+ SteamID 尾巴，给任务抽屉当标题用。"""
    for demo in demos:
        try:
            roster = json.loads(demo.get("players_json") or "[]")
        except (TypeError, ValueError):
            continue
        for p in roster:
            if str((p or {}).get("steamid")) == str(steamid) and p.get("name"):
                return str(p["name"])
    return f"…{str(steamid)[-6:]}"


def _player_demos(steamid: str, limit: int = 200,
                  map_name: Optional[str] = None) -> list[dict]:
    result = db.list_demos(steamid=steamid, map_name=map_name, sort="date",
                           limit=limit, offset=0)
    return list(result.get("items") or [])


def _map_options(demos: list[dict]) -> list[dict]:
    """这位选手打过的地图 + 场次，给玩家页的地图筛选下拉用。

    算的是**筛选之前**的那份列表：选了 de_mirage 之后下拉里还得能切回别的图，
    否则第二个选项就没了。
    """
    counts: dict[str, int] = {}
    for demo in demos:
        name = (demo.get("map_name") or "").strip()
        if name:
            counts[name] = counts.get(name, 0) + 1
    return [{"map": name, "matches": n} for name, n in sorted(counts.items())]


def _run(fn, *, name: str, label: str = "统计", subject=None):
    """慢活两种跑法：NDJSON 流（带进度）或纯 JSON。

    流式那条会排进 AI 队列，所以 `/library` 顶栏的「任务」抽屉里能看到
    "玩家统计 / 玩家 AI 数据" 这类几分钟的活；`subject` 相同的请求只算一次
    （同一场/同一个人被两个页签同时点）。
    """
    from .ai.api import stream_work

    if _wants_stream():
        return stream_work(fn, name=name, label=label, subject=subject)
    try:
        payload = fn(None)
    except Exception as exc:  # noqa: BLE001
        from .ai.models import ModelUnavailable

        kind = "models" if isinstance(exc, ModelUnavailable) else "internal"
        return jsonify({"error": f"{type(exc).__name__}: {exc}", "kind": kind}), (
            503 if kind == "models" else 500
        )
    resp = jsonify(payload)
    resp.headers["Cache-Control"] = "no-store"
    return resp


@bp.get("/api/library/players/<steamid>/stats")
def api_player_stats(steamid: str):
    """这位选手每一场的**传统统计**明细 + 跨场合计。

    第一次打开会把库里他打过的每场比赛各解码一次（每场 5~10 s，之后走磁盘
    缓存）。`?progress=1` 走 NDJSON，进度按场报。`?map=de_mirage` 只统计这张
    图上的比赛，`maps` 仍然是全部地图（下拉要能切回去）。
    """
    all_demos = _player_demos(steamid)
    map_name = (request.args.get("map") or "").strip() or None
    demos = ([d for d in all_demos if (d.get("map_name") or "") == map_name]
             if map_name else all_demos)
    refresh = request.args.get("refresh") in ("1", "true", "yes")
    total_n = len(demos)

    def run(say) -> dict:
        t0 = time.perf_counter()
        say_ = say or (lambda _p, _m: None)
        matches: list[dict] = []
        rows: list[dict] = []
        errors: list[dict] = []
        smoke_ok = True
        for i, demo in enumerate(demos):
            label = _match_label(demo)
            csz = demo.get("csz_path")

            def sub(frac: float, msg: str, _i: int = i) -> None:
                say_((_i + min(max(frac, 0.0), 1.0)) / max(1, total_n),
                     f"第 {_i + 1}/{total_n} 场 · {label} · {msg}")

            base = {"demo_id": demo.get("id"), "map": demo.get("map_name"),
                    "date": demo.get("match_date"), "label": label,
                    "rounds": int(demo.get("total_rounds") or 0)}
            if not csz or not Path(csz).is_file():
                _fail(matches, errors, base, _no_extract_msg(demo))
                continue
            try:
                st = demo_trad_stats(
                    csz, refresh=refresh, progress=sub,
                    demo_id=demo.get("id") if demo.get("id") is not None else None,
                )
            except Exception as exc:                  # noqa: BLE001
                _log(f"{label} 统计失败：{type(exc).__name__}: {exc}")
                _fail(matches, errors, base,
                      f"统计失败：{type(exc).__name__}: {exc}")
                continue
            row = next((p for p in st.get("players") or []
                        if str(p.get("steamid")) == str(steamid)), None)
            smoke_ok = smoke_ok and bool(st.get("smoke_ok"))
            if row is None:
                _fail(matches, errors, base, "这场比赛里没有这位选手")
                continue
            rows.append(row)
            matches.append({**base, "cached": bool(st.get("cached")),
                            "rounds": int(st.get("rounds") or base["rounds"]),
                            "warmup_kills": int(st.get("warmup_kills") or 0),
                            "stats": row})
            say_((i + 1) / max(1, total_n), f"第 {i + 1}/{total_n} 场 · {label} · 完成")

        return {
            "ok": True,
            "steamid": str(steamid),
            "map": map_name,
            "maps": _map_options(all_demos),
            "matches": matches,
            "totals": sum_trad(rows),
            "smoke_ok": bool(smoke_ok and rows),
            # 这些比赛里一共被排除掉多少热身击杀（0 = 平台没录热身）
            "warmup_kills": sum(m.get("warmup_kills") or 0 for m in matches),
            "errors": errors,
            "elapsed": round(time.perf_counter() - t0, 1),
        }

    return _run(run, name="player-stats",
                label=f"玩家统计 · {_player_label(demos, steamid)}",
                subject=("stats", "player", str(steamid), map_name or "", bool(refresh)))


@bp.get("/api/library/players/<steamid>/ai")
def api_player_ai(steamid: str):
    """这位选手每一场的 **AI 统计**明细 + 跨场合计。

    ⚠ 第一次调用会**真的跑模型**：库里他打过的每一场、每一回合各一次
    （20 回合 ≈ 5~8 分钟）。之后走 `app/data/ai/` 的磁盘缓存，几十毫秒。
    所以界面上这一栏是**点了「AI 数据」页签才请求**的。

    缓存命中时这条路径**只读 JSON**：`app.ai.service`（会连带 torch + numba +
    整套 CUDA 运行库，第一次十几秒）只在真的要推理时才 import。模型指纹用
    :func:`app.ai.prewarm.model_status`，它只查文件、不加载权重 —— 以前这里
    在函数第一行就 import 了 service，于是"读 12 个缓存"变成了"先等 CUDA 装完"。
    """
    from .ai import cache as ai_cache
    from .ai import prewarm, stats as ai_stats

    all_demos = _player_demos(steamid)
    map_name = (request.args.get("map") or "").strip() or None
    demos = ([d for d in all_demos if (d.get("map_name") or "") == map_name]
             if map_name else all_demos)
    stride = request.args.get("stride", type=int) or ai_cache.DEFAULT_STRIDE
    refresh = request.args.get("refresh") in ("1", "true", "yes")
    total_n = len(demos)

    ok, reason, model_key = prewarm.model_status()
    if not ok or not model_key:
        return jsonify({"error": reason or "AI 预测需要 torch（用 conda env cs-net-v5 启动）",
                        "kind": "models", "state": "unavailable"}), 503

    def run(say) -> dict:
        t0 = time.perf_counter()
        say_ = say or (lambda _p, _m: None)
        matches: list[dict] = []
        entries: list[dict] = []
        errors: list[dict] = []
        for i, demo in enumerate(demos):
            label = _match_label(demo)
            csz = demo.get("csz_path")

            def sub(frac: float, msg: str, _i: int = i) -> None:
                say_((_i + min(max(frac, 0.0), 1.0)) / max(1, total_n),
                     f"第 {_i + 1}/{total_n} 场 · {label} · {msg}")

            base = {"demo_id": demo.get("id"), "map": demo.get("map_name"),
                    "date": demo.get("match_date"), "label": label}
            if not csz or not Path(csz).is_file():
                _fail(matches, errors, base, _no_extract_msg(demo))
                continue
            key = _demo_key(csz)
            path = ai_cache.match_cache_path(key, model_key, stride)
            hit = None if refresh else ai_cache.read_match_cache(
                path, round_version=ai_cache.CACHE_VERSION
            )
            if hit is None:
                from demo_extract import codec

                sub(0.0, "解码…")
                data = codec.load(str(csz))
                hit = ai_stats.predict_match(data, csz, stride=stride,
                                             refresh=refresh, progress=sub)
                ai_stats.write_match_cache(path, hit)
            row = next((p for p in hit.get("players") or []
                        if str(p.get("steamid")) == str(steamid)), None)
            if row is None:
                _fail(matches, errors, base, "这场比赛里没有这位选手")
                continue
            entries.append({"totals": row.get("totals") or {},
                            "rounds": int(row.get("rounds") or 0)})
            matches.append({
                **base,
                "cached": bool(hit.get("cached")),
                "rounds": int(row.get("rounds") or 0),
                "stats": {k: v for k, v in row.items() if k != "per_round"},
            })
            say_((i + 1) / max(1, total_n), f"第 {i + 1}/{total_n} 场 · {label} · 完成")

        totals = ai_stats.combine(entries)
        return {
            "ok": True,
            "steamid": str(steamid),
            "map": map_name,
            "maps": _map_options(all_demos),
            "matches": matches,
            "totals": totals,
            "stride": stride,
            "probe_sec": ai_stats.KILL_PROBE_SEC,
            "errors": errors,
            "elapsed": round(time.perf_counter() - t0, 1),
        }

    return _run(run, name="player-ai",
                label=f"玩家 AI 数据 · {_player_label(demos, steamid)}",
                subject=("ai", "player", str(steamid), stride, map_name or "",
                         bool(refresh)))
