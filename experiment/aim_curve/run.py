"""把一份 demo 库里**每一次 CT↔T 击杀**变成一条「死前 2 秒对枪胜率曲线」。

这个脚本只做一件事：对每条击杀，沿着「受害者最后一个活帧」反推 3 秒（193 帧）
喂给训练好的 aim 模型，取窗口最后 2 秒（第 64..192 列，共 129 个 tick）的
`P(受害者赢)`，写进 SQLite。和回放页显示的那条弧线是同一段、同一批列。

和回放页的三个区别（都是**故意**的）
------------------------------------
1. **一杀一窗口，互不截断**。回放页为了画一条连续的弧线，用
   `app.ai.service.assign_duels()` 把每个采样点归给"死得最早"的那场对枪；补枪
   （A 死后 0.3 s B 也被杀）时，后一场的前半段会被前一场占掉。这里**不共享**
   任何窗口：每条击杀单独跑一次 `(i1, victim, killer)`，所以两条击杀挨得再近，
   后一条的 129 个点也是完整的。
2. **不读预测缓存**。回放页的 `app/data/ai/<demo>/...json` 一条回合只留一份
   `duel`（每帧一个 `p`，且已被上面那条规则挑过一场对枪），这里完全不碰它。
   模型、特征、权重都重新算。
3. **不丢早段**。回放页的弧线是画在屏幕上的，窗口里死过人就不给窗口
   （`plan_duels`）；这里遇到同样情况只记一条 `skipped`，原因写清楚。

唯一共用的缓存是 `<csz>.obs/r<回合>.npz`（逐帧遮挡）。它是**模型输入**，不是
预测结果，也不含任何"哪场对枪"的选择；重算它需要地图 mesh + 射线，和"不用缓存"
这件事无关。没有它就由 `build_round_tensors` 现算并写回（和回放页一样）。

窗口与列号（和 `app/ai/features.py` 完全一致）
----------------------------------------------
    AIM_WINDOW = 193              # 3 s × 64 Hz + 1，锚在受害者最后一个活帧 i1
    窗口          [i1 - 192, i1]
    弧线列         64 .. 192      # 第一个点已经看了 65 帧 = [死前 3 s, 死前 2 s]
    曲线值         P(受害者赢)     # 模型的 A 端 = 受害者，和回放页 duel.p 相同

死亡时间用 `round_seconds`（0 点 = `round_freeze_end`）；回合结束那一枪
（`t = ticks[-1] + 1`）也保留，和 `app/ai/service.py::_round_kills` 一致。

过滤
----
* 只留**敌人**击杀（CT↔T，双方队伍已知且不同）；
* 去掉自杀（`a == v`）、世界伤害（`a < 0` / `v < 0`，含摔死）、C4 爆炸
  （`w` 是 `C4 Explosive`，无论击杀者是谁）；
* 默认保留手雷 / 火 / 刀（和回放页的弧线一致，模型也是在这些击杀上训的），
  要只看枪械可以加 `--exclude-utility`；
* 死得太早的击杀（`i1 < 192`，或 `kill_seconds < 3 s`）**报告并过滤**：窗口
  不够 3 秒，第一个记录点就不是"死前 3 s → 死前 2 s"了。

输出
----
    <out>/aim_curve.db      SQLite（表：meta / demos / kills / skips）
    <out>/summary.json      本次运行的汇总（含跳过原因计数、磁盘估算）
    <out>/early_kills.csv   `reason='early_kill'` 的逐条明细

读回：

    from experiment.aim_curve.store import load_curves
    d = load_curves("experiment/aim_curve/out/aim_curve.db")
    d["p_killer"].shape      # (N, 129)，第 0 列 = 死前 2 s，最后一列 = 死前最后一帧

用法：

    python -m experiment.aim_curve.run --library D:\\cs-net-sgp-major-stage-3
    python -m experiment.aim_curve.run --library ... --dry-run   # 只扫不跑模型

    # 只跑一份 demo / 冒烟
    python -m experiment.aim_curve.run --demo '*m1-inferno*' --limit 1
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np

# ── 仓库路径（`python experiment/aim_curve/run.py` 和 `-m` 都能跑）──────────
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (str(_REPO_ROOT), str(_REPO_ROOT / "tools")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

try:  # 包内运行（`python -m experiment.aim_curve.run`）
    from .features import build_round_tensors
    from .obstruction import ObstructionSource
    from .store import (
        CURVE_FRAMES,
        CURVE_START_COL,
        SCHEMA_VERSION,
        TICK_HZ,
        CurveStore,
        write_early_kills_csv,
    )
except ImportError:  # 直接 `python experiment/aim_curve/run.py` 时
    from features import build_round_tensors  # type: ignore[no-redef]
    from obstruction import ObstructionSource  # type: ignore[no-redef]
    from store import (  # type: ignore[no-redef]
        CURVE_FRAMES,
        CURVE_START_COL,
        SCHEMA_VERSION,
        TICK_HZ,
        CurveStore,
        write_early_kills_csv,
    )

from app.ai.features import AIM_WINDOW, RoundTensors  # noqa: E402
from app.ai.models import pinned_run  # noqa: E402
from demo_extract import codec  # noqa: E402
from scripts.training_data.constants import MAP_TO_IDX, N_PLAYERS  # noqa: E402
from scripts.training_data.features import round_events  # noqa: E402
from scripts.training_data.tasks._util import late_kills, last_alive  # noqa: E402

#: 用户给的库地址（`--library` 不传时用它）。
DEFAULT_LIBRARY = Path(r"D:\cs-net-sgp-major-stage-3")


@dataclass(frozen=True)
class Library:
    """一个输入库及其 stage 标签（`stage1` / `stage2` / `stage3`）。"""

    stage: str
    path: Path

    def as_arg(self) -> str:
        return f"{self.stage}={self.path}"


_STAGE_IN_NAME = re.compile(r"stage[-_ ]?(\d+)", re.IGNORECASE)


def infer_stage(path: Path) -> str:
    """从库目录名推断 stage；`...-stage-2` → `stage2`。"""
    m = _STAGE_IN_NAME.search(path.name)
    if m:
        return f"stage{int(m.group(1))}"
    return path.name or "stage"


def parse_library_args(values: Optional[list[str]]) -> list[Library]:
    """`--library [STAGE=]PATH`（可重复）→ 带标签的 :class:`Library` 列表。"""
    raw = list(values) if values else [str(DEFAULT_LIBRARY)]
    out: list[Library] = []
    seen_stages: set[str] = set()
    for value in raw:
        head, sep, tail = str(value).partition("=")
        if head and sep and tail and re.fullmatch(r"[A-Za-z0-9_.+-]+", head) \
                and not Path(value).exists():
            stage, path = head, Path(tail)
        else:
            path, stage = Path(value), ""
        path = path.expanduser().resolve()
        stage = stage or infer_stage(path)
        if stage in seen_stages:
            raise SystemExit(f"[error] 重复的 stage 标签：{stage!r}")
        seen_stages.add(stage)
        out.append(Library(stage=stage, path=path))
    return out


#: 窗口最后 2 秒在 193 帧窗口里的起点：`192 - 128 = 64`。
CURVE_START = AIM_WINDOW - 1 - (CURVE_FRAMES - 1)
assert CURVE_START == CURVE_START_COL == 64, "弧线列号和 app/ai/features.py 对不上"
assert CURVE_FRAMES == AIM_WINDOW - CURVE_START, "曲线长度和 AIM_WINDOW 对不上"
assert abs(TICK_HZ - 64.0) < 1e-9

#: 死得比这更早的击杀过滤掉（理论上不该存在）。
EARLY_SECONDS = 3.0

#: 投掷物 / 火 的武器名（`--exclude-utility` 用）。C4 已经在主流程里无条件排除。
UTILITY_WEAPONS = frozenset({
    "High Explosive Grenade", "Flashbang", "Smoke Grenade",
    "Molotov", "Incendiary Grenade", "Decoy Grenade",
})

#: dry-run 的磁盘估算（B/杀）。动态部分主要是 516 B 的曲线 BLOB；实测一整行
#: 加上四个索引/页开销约 1.6 KB（见 README 的实测表）。真实运行结束会用
#: `summary["bytes_per_kill"]` 覆盖。
EST_BYTES_PER_KILL = 1600


# ═══════════════════════════════════════════════════════════════════════════
# 时间 / 玩家
# ═══════════════════════════════════════════════════════════════════════════


def seconds_at_tick(rnd: dict, tick: int) -> float:
    """tick → 回合内秒数（0 点 = `round_freeze_end`）。

    采样是逐 tick 的，`np.interp` 就是精确值；回合结束那一枪落在
    `ticks[-1] + 1`，用最后一段的斜率外推一格。
    """
    ticks = np.asarray(rnd.get("ticks") or [], dtype=np.int64)
    secs = np.asarray(rnd.get("round_seconds") or [], dtype=np.float64)
    if ticks.size == 0 or secs.size != ticks.size:
        raise ValueError("回合没有 ticks / round_seconds")
    if tick <= int(ticks[0]):
        return float(secs[0] + (tick - int(ticks[0])) / TICK_HZ)
    if tick <= int(ticks[-1]):
        return float(np.interp(tick, ticks, secs))
    if ticks.size > 1 and int(ticks[-1]) != int(ticks[-2]):
        step = (secs[-1] - secs[-2]) / (int(ticks[-1]) - int(ticks[-2]))
    else:
        step = 1.0 / TICK_HZ
    return float(secs[-1] + (tick - int(ticks[-1])) * step)


def player_record(data: dict, slot: int) -> tuple[str, str]:
    """槽位 → `(name, steamid)`；缺记录时给 `P{slot}` / 空串。"""
    players = data.get("players") or []
    if 0 <= slot < len(players):
        rec = players[slot] or {}
        name = str(rec.get("name") or f"P{slot}")
        steamid = str(rec.get("steamid") or "")
        return name, steamid
    return f"P{slot}", ""


# ═══════════════════════════════════════════════════════════════════════════
# 扫描：一条击杀能不能算、死得早不早
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class Candidate:
    """一条可以送进模型的击杀（窗口一定满 193 帧、双方全程活着）。"""

    round_idx: int
    round_id: int
    killer_slot: int
    victim_slot: int
    killer_name: str
    killer_steamid: str
    killer_team: str
    victim_name: str
    victim_steamid: str
    victim_team: str
    kill_tick: int
    kill_seconds: float
    window_end_index: int
    window_end_tick: int
    window_end_seconds: float
    start: int
    weapon: str
    hs: bool
    dmg: int
    late: bool


@dataclass
class Skip:
    """一条被过滤的击杀（含早杀；`reason` 是机器可读的短标签）。"""

    round_idx: int
    round_id: int
    killer_slot: int
    victim_slot: int
    killer_name: str
    victim_name: str
    kill_tick: Optional[int]
    kill_seconds: Optional[float]
    reason: str
    detail: str


@dataclass
class DemoScan:
    """一份 demo 的扫描结果：每回合的候选 + 全部跳过记录。"""

    demo: str
    map_name: str
    by_round: list[list[Candidate]] = field(default_factory=list)
    skips: list[Skip] = field(default_factory=list)

    @property
    def candidates(self) -> int:
        return sum(len(c) for c in self.by_round)

    @property
    def rounds_used(self) -> int:
        return sum(1 for c in self.by_round if c)

    @property
    def early(self) -> int:
        return sum(1 for s in self.skips if s.reason == "early_kill")


def _skip_row(
    data: dict, rnd: dict, round_idx: int, a: int, v: int, t: Optional[int],
    reason: str, detail: str,
) -> Skip:
    killer, _ = player_record(data, a) if a >= 0 else ("world", "")
    victim, _ = player_record(data, v) if v >= 0 else ("world", "")
    try:
        secs = seconds_at_tick(rnd, int(t)) if t is not None else None
    except (ValueError, IndexError):
        secs = None
    return Skip(
        round_idx=round_idx,
        round_id=int(rnd.get("id", round_idx)),
        killer_slot=int(a),
        victim_slot=int(v),
        killer_name=killer,
        victim_name=victim,
        kill_tick=int(t) if t is not None else None,
        kill_seconds=secs,
        reason=reason,
        detail=detail,
    )


def scan_round(
    data: dict,
    round_idx: int,
    *,
    early_seconds: float = EARLY_SECONDS,
    exclude_utility: bool = False,
    weapon_names: Optional[dict[int, str]] = None,
) -> tuple[list[Candidate], list[Skip]]:
    """一个回合的所有击杀 → `(可算的, 跳过的)`。

    只读 `rnd` 里的原始列（alive / teams / events / ticks / round_seconds），
    **不碰** `_Round` / 遮挡：早杀和自杀在造张量之前就该被挑出来，否则一个
    16 回合的 demo 会为几百条无关击杀白算特征。
    """
    rnd = (data.get("rounds") or [])[round_idx]
    ticks = np.asarray(rnd.get("ticks") or [], dtype=np.int64)
    secs = np.asarray(rnd.get("round_seconds") or [], dtype=np.float64)
    n_frames = int(ticks.size)
    if n_frames == 0 or secs.size != n_frames:
        return [], []

    raw_players = rnd.get("players") or []
    # 模型的槽位恒是 `N_PLAYERS` 个（张量形状固定），所以越界的击杀**永远**不能
    # 进 batch：曾经这里用的是文件里的球员数（11），于是 10 号槽被放进了
    # `pair`，在 GPU 的 index kernel 里断言失败、把整个进程的 CUDA context 弄坏。
    n_pl = min(len(raw_players), N_PLAYERS)
    alive = [np.asarray(p.get("alive") or [], dtype=bool) for p in raw_players]
    teams = [str(t or "").upper() for t in (rnd.get("teams") or [])]
    inv_weapons = weapon_names or {}

    events: list[dict] = list(round_events(rnd, "kills"))
    events.extend(late_kills(rnd, n_frames=n_frames))
    events.sort(key=lambda e: (int(e.get("t", -1)), int(e.get("a", -1)),
                               int(e.get("v", -1))))

    out: list[Candidate] = []
    skips: list[Skip] = []

    def skip(a: int, v: int, t: Optional[int], reason: str, detail: str) -> None:
        skips.append(_skip_row(data, rnd, round_idx, a, v, t, reason, detail))

    for e in events:
        a = int(e.get("a", -1))
        v = int(e.get("v", -1))
        t = int(e["t"]) if e.get("t") is not None else None
        if t is None:
            skip(a, v, None, "bad_event", "缺少 t")
            continue
        if a < 0 or v < 0:
            skip(a, v, t, "world", f"a={a}, v={v}（摔死 / 世界伤害 / C4 无归属）")
            continue
        if a == v:
            skip(a, v, t, "suicide", "a == v")
            continue
        if a >= n_pl or v >= n_pl:
            skip(a, v, t, "bad_slot", f"a={a}, v={v}, n_pl={n_pl}")
            continue

        ta = teams[a] if a < len(teams) else ""
        tv = teams[v] if v < len(teams) else ""
        if ta not in ("CT", "T") or tv not in ("CT", "T"):
            skip(a, v, t, "unknown_team", f"team[a]={ta!r}, team[v]={tv!r}")
            continue
        if ta == tv:
            skip(a, v, t, "team_kill", f"双方都是 {ta}")
            continue

        w = int(e.get("w", -1)) if e.get("w") is not None else -1
        weapon = inv_weapons.get(w, f"weapon#{w}" if w >= 0 else "?")
        if weapon.startswith("C4"):
            skip(a, v, t, "c4", "C4 爆炸，不是对枪")
            continue
        if exclude_utility and weapon in UTILITY_WEAPONS:
            skip(a, v, t, "utility", f"weapon={weapon}")
            continue

        i_event = int(e.get("i", -1))
        if i_event < 0:
            skip(a, v, t, "bad_event", "没有采样下标 i")
            continue
        # 回合结束那一枪的 i 是 n_frames，last_alive 自己会夹到最后一条采样。
        i1 = last_alive(alive[v], min(i_event, n_frames - 1))
        if i1 < 0:
            skip(a, v, t, "victim_never_alive",
                 f"击杀前受害者一次都没活过（i_event={i_event}）")
            continue

        try:
            kill_seconds = seconds_at_tick(rnd, t)
        except (ValueError, IndexError) as exc:
            skip(a, v, t, "bad_time", f"{type(exc).__name__}: {exc}")
            continue

        start = i1 - (AIM_WINDOW - 1)
        if start < 0 or kill_seconds < early_seconds:
            skip(
                a, v, t, "early_kill",
                f"kill={kill_seconds:.4f}s（阈值 {early_seconds:g}s）, "
                f"window_end={float(secs[i1]):.4f}s, i1={i1}, start={start}",
            )
            continue

        window_v = alive[v][start:i1 + 1]
        window_a = alive[a][start:i1 + 1]
        if not bool(window_v.all()):
            first_dead = int(np.flatnonzero(~window_v)[0]) + start
            skip(a, v, t, "window_dead_victim",
                 f"窗口 [{start},{i1}] 里受害者在第 {first_dead} 帧不活")
            continue
        if not bool(window_a.all()):
            first_dead = int(np.flatnonzero(~window_a)[0]) + start
            skip(a, v, t, "window_dead_killer",
                 f"窗口 [{start},{i1}] 里击杀者在第 {first_dead} 帧不活")
            continue

        killer_name, killer_steamid = player_record(data, a)
        victim_name, victim_steamid = player_record(data, v)
        out.append(Candidate(
            round_idx=round_idx,
            round_id=int(rnd.get("id", round_idx)),
            killer_slot=a,
            victim_slot=v,
            killer_name=killer_name,
            killer_steamid=killer_steamid,
            killer_team=ta,
            victim_name=victim_name,
            victim_steamid=victim_steamid,
            victim_team=tv,
            kill_tick=t,
            kill_seconds=kill_seconds,
            window_end_index=int(i1),
            window_end_tick=int(ticks[i1]),
            window_end_seconds=float(secs[i1]),
            start=int(start),
            weapon=weapon,
            hs=bool(e.get("hs")),
            dmg=int(e.get("dmg") or 0),
            late=bool(t > int(ticks[-1])),
        ))

    return out, skips


def scan_demo(
    data: dict,
    path: Path,
    *,
    early_seconds: float = EARLY_SECONDS,
    exclude_utility: bool = False,
) -> DemoScan:
    """整份 demo 的扫描（不建遮挡、不跑模型）。"""
    demo = path.stem
    map_name = str((data.get("meta") or {}).get("map") or "")
    raw_weapons = data.get("weapons") or {}
    inv_weapons = {int(v): str(k) for k, v in raw_weapons.items()}
    out = DemoScan(demo=demo, map_name=map_name)
    for round_idx in range(len(data.get("rounds") or [])):
        cands, skips = scan_round(
            data, round_idx,
            early_seconds=early_seconds,
            exclude_utility=exclude_utility,
            weapon_names=inv_weapons,
        )
        out.by_round.append(cands)
        out.skips.extend(skips)
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 模型
# ═══════════════════════════════════════════════════════════════════════════


class AimRunner:
    """只加载 aim（不加载 spatial）的推理壳，一次前向吃一批 193 帧窗口。

    和 `app/ai/service.py::Predictor.run_aim` 用同一条路径：`RoundTensors.aim_arrays`
    拼 batch（和训练 `collate_aim` 同一个约定），概率只从
    `training.calibration.load_inference(...).probs()` 出（带 T / bias）。
    """

    def __init__(
        self,
        weights: str | Path,
        config: Optional[str | Path] = None,
        *,
        device: Optional[str] = None,
        chunk: int = 16,
    ) -> None:
        import torch

        from training.calibration import default_config_path, load_inference

        self.weights = Path(weights)
        self.config = Path(config) if config is not None else default_config_path(self.weights)
        self.chunk = max(1, int(chunk))
        self.torch = torch
        self.inf = load_inference("aim", self.weights, self.config, device=device)
        self.device = self.inf.device
        self.amp = self.device.type == "cuda"

    def info(self) -> dict[str, Any]:
        return {
            "name": self.weights.stem,
            "weights": str(self.weights),
            "config": str(self.config),
            "device": str(self.device),
            "params": int(self.inf.n_params),
            "epoch": self.inf.epoch,
            "step": self.inf.step,
            "best": self.inf.best,
        }

    def run(
        self, tensors: RoundTensors, entries: Iterable[tuple[int, int, int]]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """`[(窗口终点 i1, A=受害者, B=击杀者), …]` → `(probs, starts, lengths)`。

        `probs` 是 `(行, AIM_WINDOW)` 的 **P(A 击杀 B)**，即 P(受害者赢)。
        调用方按 `列号 = 帧号 - starts[row]` 取列。
        """
        entries = list(entries)
        n = len(entries)
        out = np.zeros((n, AIM_WINDOW), dtype=np.float32)
        starts = np.zeros(n, dtype=np.int64)
        lengths = np.zeros(n, dtype=np.int64)
        if n == 0:
            return out, starts, lengths

        torch = self.torch
        with torch.inference_mode():
            for s in range(0, n, self.chunk):
                part = entries[s:s + self.chunk]
                arrays, st, ln = tensors.aim_arrays(part)
                batch = {
                    k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device)
                    for k, v in arrays.items()
                }
                if self.amp:
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        probs = self.inf.probs(batch)
                else:
                    probs = self.inf.probs(batch)
                b = len(part)
                out[s:s + b] = probs.float().cpu().numpy()
                starts[s:s + b] = st
                lengths[s:s + b] = ln
        return out, starts, lengths


# ═══════════════════════════════════════════════════════════════════════════
# 输出行
# ═══════════════════════════════════════════════════════════════════════════


def kill_row(
    cand: Candidate, p_victim: np.ndarray, stage: str = ""
) -> dict[str, Any]:
    p = np.asarray(p_victim, dtype=np.float32).reshape(-1)
    if p.size != CURVE_FRAMES:
        raise ValueError(f"曲线长度 {p.size} != {CURVE_FRAMES}")
    if not bool(np.isfinite(p).all()):
        raise ValueError("曲线里出现 NaN / Inf")
    return {
        "demo": None,  # 调用方填
        "stage": stage,
        "map": None,
        "round_idx": cand.round_idx,
        "round_id": cand.round_id,
        "killer_slot": cand.killer_slot,
        "victim_slot": cand.victim_slot,
        "killer_name": cand.killer_name,
        "killer_steamid": cand.killer_steamid,
        "killer_team": cand.killer_team,
        "victim_name": cand.victim_name,
        "victim_steamid": cand.victim_steamid,
        "victim_team": cand.victim_team,
        "kill_tick": cand.kill_tick,
        "kill_seconds": cand.kill_seconds,
        "window_end_tick": cand.window_end_tick,
        "window_end_seconds": cand.window_end_seconds,
        "weapon": cand.weapon,
        "hs": int(bool(cand.hs)),
        "dmg": cand.dmg,
        "late": int(bool(cand.late)),
        "p_victim": p,
        "p_start": float(p[0]),
        "p_end": float(p[-1]),
    }


def skip_row(
    skip: Skip, *, demo: str, map_name: str, stage: str = ""
) -> dict[str, Any]:
    return {
        "demo": demo,
        "stage": stage,
        "map": map_name,
        "round_idx": skip.round_idx,
        "round_id": skip.round_id,
        "killer_slot": skip.killer_slot,
        "victim_slot": skip.victim_slot,
        "killer_name": skip.killer_name,
        "victim_name": skip.victim_name,
        "kill_tick": skip.kill_tick,
        "kill_seconds": skip.kill_seconds,
        "reason": skip.reason,
        "detail": skip.detail,
    }


# ═══════════════════════════════════════════════════════════════════════════
# 入口
# ═══════════════════════════════════════════════════════════════════════════


def find_csz(library: Path) -> list[Path]:
    """`<library>/csz/**.csz`（也认直接给一个 .csz）。"""
    library = library.expanduser()
    if library.is_file() and library.suffix.lower() == ".csz":
        return [library]
    roots = [library / "csz", library]
    for root in roots:
        if root.is_dir():
            files = sorted(p for p in root.rglob("*.csz") if p.is_file())
            if files:
                return files
    return []


def filter_demos(files: list[Path], patterns: Optional[list[str]],
                 limit: Optional[int]) -> list[Path]:
    if patterns:
        out = [p for p in files
               if any(fnmatch.fnmatch(p.name, pat) or fnmatch.fnmatch(p.stem, pat)
                      for pat in patterns)]
    else:
        out = list(files)
    if limit is not None:
        out = out[:max(0, int(limit))]
    return out


def dry_run(files: list[Path], args: argparse.Namespace) -> dict[str, Any]:
    """只扫 csz：不加载 torch / 权重，不建遮挡，不写 DB。"""
    print(f"[dry-run] {len(files)} 份 csz，库 {args.library}", flush=True)
    t0 = time.perf_counter()
    skip_reasons: Counter[str] = Counter()
    early: list[dict[str, Any]] = []
    total_rounds = 0
    rounds_used = 0
    total_kills = 0
    failed: list[dict[str, str]] = []

    for i, path in enumerate(files, 1):
        try:
            data = codec.load(path)
            if not str(data.get("format") or "").startswith("cs2.demo."):
                raise ValueError(f"不是 cs2.demo（format={data.get('format')!r}）")
            map_name = str((data.get("meta") or {}).get("map") or "")
            if map_name not in MAP_TO_IDX:
                raise ValueError(f"地图 {map_name!r} 不在训练的 8 张图里")
            scan = scan_demo(
                data, path,
                early_seconds=EARLY_SECONDS,
                exclude_utility=args.exclude_utility,
            )
            total_rounds += len(data.get("rounds") or [])
            rounds_used += scan.rounds_used
            total_kills += scan.candidates
            for s in scan.skips:
                skip_reasons[s.reason] += 1
                if s.reason == "early_kill":
                    early.append({
                        "demo": path.stem,
                        "stage": args.stage_by_demo.get(path.stem, ""),
                        "map": map_name,
                        "round_id": s.round_id,
                        "killer": s.killer_name, "victim": s.victim_name,
                        "kill_tick": s.kill_tick, "kill_seconds": s.kill_seconds,
                        "detail": s.detail,
                    })
            print(
                f"[{i:>3}/{len(files)}] {path.stem}  "
                f"{args.stage_by_demo.get(path.stem, '')}  {map_name}  "
                f"rounds={len(data.get('rounds') or [])}  kills={scan.candidates}  "
                f"early={scan.early}  {time.perf_counter() - t0:6.1f}s",
                flush=True,
            )
            del data
        except Exception as exc:  # noqa: BLE001 - 一份坏文件不该中断扫描
            failed.append({"demo": path.stem, "error": f"{type(exc).__name__}: {exc}"})
            print(f"[{i:>3}/{len(files)}] {path.stem}  FAILED: {exc}", flush=True)
            if args.fail_fast:
                raise

    est = int(total_kills * EST_BYTES_PER_KILL)
    summary = {
        "mode": "dry-run",
        "library": str(args.library),
        "libraries": [
            {"stage": lib.stage, "path": str(lib.path)}
            for lib in getattr(args, "libs", [])
        ],
        "demos": len(files),
        "failed": failed,
        "rounds": total_rounds,
        "rounds_used": rounds_used,
        "kills": total_kills,
        "early_kills": len(early),
        "early_kills_detail": early,
        "skip_reasons": dict(skip_reasons.most_common()),
        "curve_frames": CURVE_FRAMES,
        "estimated_bytes_per_kill": EST_BYTES_PER_KILL,
        "estimated_db_bytes": est,
        "estimated_db_mib": round(est / (1024 * 1024), 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    return summary


def print_early(rows: list[dict[str, Any]], limit: int = 50) -> None:
    if not rows:
        print("[early] 没有「回合开始后 3 秒内」的击杀。", flush=True)
        return
    print(f"\n[early] ⚠ 发现 {len(rows)} 条死得早于 3 s 的击杀（已过滤）：", flush=True)
    for r in rows[:limit]:
        print(
            f"    {r['demo']}  {r['map']}  r{r['round_id']}  "
            f"{r['killer']} -> {r['victim']}  "
            f"kill={r['kill_seconds']:.4f}s  ({r['detail']})",
            flush=True,
        )
    if len(rows) > limit:
        print(f"    … 还有 {len(rows) - limit} 条，见 early_kills.csv", flush=True)
    print("", flush=True)


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )


class _RosterUnsupported(RuntimeError):
    """阵容不是 10 人：这场不做 AI（不是错误 —— 模型没有对应的输入形状）。"""


class _Poisoned(RuntimeError):
    """GPU context 已经坏了（device-side assert）：这个进程不能再算任何一份。"""


#: 子进程退出码：CUDA context 中毒。父进程要从下一份 demo 重开一个干净进程。
EXIT_POISON = 3

#: 命中这些串 = 整个进程的 GPU 都废了，不是一个回合算错了。
_POISON_MARKS = (
    "device-side assert",
    "CUDA error",
    "illegal memory access",
    "misaligned address",
    "unspecified launch failure",
)


def _is_cuda_poison(exc: BaseException) -> bool:
    """这个异常是不是"这个进程的 CUDA context 已经不可用"那种。

    device-side assert 是 **sticky** 的：断言之后同一进程里任何 kernel 都返回
    同一个错（实测连 `torch.zeros(4, device='cuda')+1` 都会），PyTorch 没有
    reset API。所以只能记住它、退出进程，由父进程换一个干净的。
    """
    text = f"{type(exc).__name__}: {exc}"
    return (
        type(exc).__name__ in ("AcceleratorError", "CudaError")
        or any(mark in text for mark in _POISON_MARKS)
    )


def run_demo(
    store: CurveStore,
    runner: AimRunner,
    obs: ObstructionSource,
    path: Path,
    *,
    exclude_utility: bool,
    fail_fast: bool,
    stage: str = "",
) -> dict[str, Any]:
    """一份 demo：扫 → 逐回合建张量 → 逐杀推理 → 写库。"""
    t0 = time.perf_counter()
    st = path.stat()
    demo = path.stem
    store.clear_demo(demo)
    map_name = ""
    n_rounds = 0

    try:
        data = codec.load(path)
        fmt = str(data.get("format") or "")
        if not fmt.startswith("cs2.demo."):
            raise ValueError(f"不是 cs2.demo（format={fmt!r}）")
        map_name = str((data.get("meta") or {}).get("map") or "")
        if map_name not in MAP_TO_IDX:
            raise ValueError(f"地图 {map_name!r} 不在训练的 8 张图里（{sorted(MAP_TO_IDX)}）")
        n_rounds = len(data.get("rounds") or [])
        # 模型只支持固定 10 人（5v5）：不是 10 人的场直接跳过，不碰 GPU。
        roster = len(data.get("players") or [])
        if roster != N_PLAYERS:
            raise _RosterUnsupported(
                f"阵容 {roster} 人（模型只支持 {N_PLAYERS} 人固定 5v5，"
                "有替补 / 换人 / 没上场的 demo 不做 AI）"
            )

        scan = scan_demo(data, path, exclude_utility=exclude_utility)
        rows: list[dict[str, Any]] = []
        for round_idx, cands in enumerate(scan.by_round):
            if not cands:
                continue
            rnd = (data.get("rounds") or [])[round_idx]
            obstruction = obs.get(path, rnd, map_name)
            tensors = build_round_tensors(
                data, round_idx, obstruction, csz_path=path
            )
            entries = [(c.window_end_index, c.victim_slot, c.killer_slot)
                       for c in cands]
            probs, starts, lengths = runner.run(tensors, entries)
            for row_i, cand in enumerate(cands):
                if int(starts[row_i]) != cand.start:
                    raise RuntimeError(
                        f"窗口起点对不上：{starts[row_i]} != {cand.start} "
                        f"（{demo} r{cand.round_id}）")
                if int(lengths[row_i]) != AIM_WINDOW:
                    raise RuntimeError(
                        f"窗口长度 {lengths[row_i]} != {AIM_WINDOW} "
                        f"（{demo} r{cand.round_id}）")
                p = probs[row_i, CURVE_START:CURVE_START + CURVE_FRAMES]
                row = kill_row(cand, p, stage=stage)
                row["demo"] = demo
                row["map"] = map_name
                rows.append(row)
            del tensors

        store.add_skips(
            skip_row(s, demo=demo, map_name=map_name, stage=stage)
            for s in scan.skips
        )
        n = store.add_kills(rows)
        elapsed = time.perf_counter() - t0
        store.finish_demo(
            demo=demo,
            stage=stage,
            csz_path=str(path),
            map_name=map_name,
            n_rounds=len(data.get("rounds") or []),
            n_rounds_used=scan.rounds_used,
            n_candidates=scan.candidates,
            n_kills=n,
            n_early=scan.early,
            n_skips=len(scan.skips),
            csz_bytes=st.st_size,
            csz_mtime_ns=st.st_mtime_ns,
            status="done",
            elapsed_s=elapsed,
        )
        return {
            "demo": demo, "map": map_name, "kills": n,
            "early": scan.early, "skips": len(scan.skips), "elapsed_s": elapsed,
        }
    except _RosterUnsupported as exc:
        elapsed = time.perf_counter() - t0
        store.clear_demo(demo)
        store.finish_demo(
            demo=demo,
            stage=stage,
            csz_path=str(path),
            map_name=map_name,
            n_rounds=n_rounds,
            n_rounds_used=0,
            n_candidates=0,
            n_kills=0,
            n_early=0,
            n_skips=0,
            csz_bytes=st.st_size,
            csz_mtime_ns=st.st_mtime_ns,
            status="skipped",
            error=str(exc),
            elapsed_s=elapsed,
        )
        print(f"skip（{exc}）", flush=True)
        return {"demo": demo, "skipped": str(exc)}
    except Exception as exc:
        elapsed = time.perf_counter() - t0
        store.clear_demo(demo)
        store.finish_demo(
            demo=demo,
            stage=stage,
            csz_path=str(path),
            map_name=map_name,
            n_rounds=n_rounds,
            n_rounds_used=0,
            n_candidates=0,
            n_kills=0,
            n_early=0,
            n_skips=0,
            csz_bytes=st.st_size,
            csz_mtime_ns=st.st_mtime_ns,
            status="error",
            error=f"{type(exc).__name__}: {exc}",
            elapsed_s=elapsed,
        )
        print(f"    FAILED: {type(exc).__name__}: {exc}", flush=True)
        if _is_cuda_poison(exc):
            # 已经记进 DB 了，但这个进程的 GPU 不能再用了：交给父进程重开。
            raise _Poisoned(
                f"{demo}: {type(exc).__name__}: {str(exc).splitlines()[0]}"
            ) from exc
        if fail_fast:
            raise
        return {"demo": demo, "error": f"{type(exc).__name__}: {exc}"}


def _open_runner(args: argparse.Namespace) -> tuple[AimRunner, dict[str, Any]]:
    """加载 aim 权重（父进程不加载 —— 只有干活的子进程才占显存）。"""
    try:
        if args.weights:
            weights = Path(args.weights).expanduser()
            config = Path(args.config).expanduser() if args.config else None
            name = weights.stem
        else:
            ref = pinned_run("aim")
            weights, config, name = ref.weights, ref.config, ref.name
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"找不到 aim 权重：{exc}") from exc
    if not weights.is_file():
        raise RuntimeError(f"权重不存在：{weights}")

    print(f"[model] 加载 {name}（{weights.name}）…", flush=True)
    try:
        runner = AimRunner(
            weights, config, device=None if args.device == "auto" else args.device,
            chunk=args.batch,
        )
    except Exception as exc:  # noqa: BLE001
        raise RuntimeError(f"模型加载失败：{type(exc).__name__}: {exc}") from exc
    info = runner.info()
    print(f"[model] device={info['device']} params={info['params'] / 1e6:.1f}M", flush=True)
    return runner, info


def _run_child(files: list[Path], args: argparse.Namespace) -> tuple[int, dict[str, Any]]:
    """一个进程里跑完 `files`：加载模型 → 逐份算 → 写 DB。中毒时返回 `EXIT_POISON`。

    这是**唯一**碰 GPU 的地方。父进程（`:func:`run_all`）从不加载模型，所以
    "一份 demo 把 CUDA context 弄坏"只会结束这一个子进程，剩下的 demo 由父进程
    换一个新进程接着跑 —— 一份出错不再连坐整批。
    """
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "aim_curve.db"

    try:
        runner, info = _open_runner(args)
    except RuntimeError as exc:
        print(f"[error] {exc}", flush=True)
        return 2, {"results": [], "obstruction": None, "elapsed": 0.0}

    store = CurveStore(db_path)
    store.set_meta({
        "schema_version": SCHEMA_VERSION,
        "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "library": str(args.library),
        "libraries": [
            {"stage": lib.stage, "path": str(lib.path)}
            for lib in getattr(args, "libs", [])
        ],
        "stages": sorted(set(args.stage_by_demo.values())),
        "tick_hz": TICK_HZ,
        "aim_window": AIM_WINDOW,
        "curve_start_col": CURVE_START,
        "curve_frames": CURVE_FRAMES,
        "curve_owner": "victim",
        "early_seconds": EARLY_SECONDS,
        "exclude_utility": bool(args.exclude_utility),
        "model": info,
    })

    done = store.done_demos_by_stage()
    obs = ObstructionSource(
        verify=not args.no_obs_verify,
        write_back=args.write_obs,
    )
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    code = 0

    for i, path in enumerate(files, 1):
        st = path.stat()
        demo = path.stem
        stage = args.stage_by_demo.get(demo, "")
        if not args.no_resume and not args.overwrite and done.get((stage, demo)) == (
            st.st_size, st.st_mtime_ns
        ):
            print(f"[{i:>3}/{len(files)}] {demo}  skip（已算完）", flush=True)
            continue

        print(f"[{i:>3}/{len(files)}] {demo} …", end=" ", flush=True)
        try:
            res = run_demo(
                store, runner, obs, path,
                exclude_utility=args.exclude_utility,
                fail_fast=args.fail_fast,
                stage=stage,
            )
        except _Poisoned as exc:
            # `run_demo` 已经把这一份记成 error 了；这个进程的 GPU 不能再算。
            store.conn.commit()
            print(
                f"\n[poison] {exc}\n"
                f"[poison] 这个进程的 CUDA context 已损坏，接下来换一个新进程",
                flush=True,
            )
            code = EXIT_POISON
            break
        results.append(res)
        if "skipped" in res or "error" in res:
            pass                    # `run_demo` 已经把那句话打出来了
        else:
            print(
                f"{res['kills']} kills  early={res['early']}  "
                f"skips={res['skips']}  {res['elapsed_s']:.1f}s  "
                f"({time.perf_counter() - t0:.0f}s total)",
                flush=True,
            )
        # 每个 demo 结束都刷新一次：中途 Ctrl+C / 崩溃也能留下已完成的回合。
        store.conn.commit()

    store.conn.commit()
    elapsed = time.perf_counter() - t0
    store.close()
    return code, {
        "results": results,
        "obstruction": obs.stats(),
        "elapsed": elapsed,
    }


def _child_env() -> dict[str, str]:
    """子进程的 `PYTHONPATH`（`-m experiment.aim_curve.run` 要能找到这个仓库）。"""
    env = dict(os.environ)
    paths = [str(_REPO_ROOT), str(_REPO_ROOT / "tools")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    return env


def _child_cmd(files: list[Path], args: argparse.Namespace) -> list[str]:
    """父进程派给子进程的命令行。`--overwrite` 不转发（只有父进程删库）。"""
    # 路径都解析成绝对路径：子进程的 cwd 是仓库根目录，父进程可能在别处。
    out_dir = Path(args.out).expanduser().resolve()
    cmd = [
        sys.executable, "-m", "experiment.aim_curve.run", "--worker",
        "--out", str(out_dir),
        "--device", args.device,
        "--batch", str(args.batch),
    ]
    for lib in getattr(args, "libs", []):
        cmd += ["--library", lib.as_arg()]
    for flag, value in (("--weights", args.weights), ("--config", args.config)):
        if value:
            cmd += [flag, str(Path(value).expanduser().resolve())]
    for flag, on in (
        ("--exclude-utility", args.exclude_utility),
        ("--no-obs-verify", args.no_obs_verify),
        ("--write-obs", args.write_obs),
        ("--fail-fast", args.fail_fast),
        ("--no-resume", args.no_resume),
    ):
        if on:
            cmd.append(flag)
    for path in files:
        cmd += ["--demo", path.stem]
    return cmd


def _pending(files: list[Path], args: argparse.Namespace, db_path: Path) -> list[Path]:
    """还没算过的 demo（`done` / `skipped` 算有结论；csz 变了要重算）。"""
    if args.no_resume or args.overwrite:
        return list(files)
    store = CurveStore(db_path)
    try:
        done = store.done_demos_by_stage()
    finally:
        store.close()
    out: list[Path] = []
    for path in files:
        st = path.stat()
        stage = args.stage_by_demo.get(path.stem, "")
        if done.get((stage, path.stem)) != (st.st_size, st.st_mtime_ns):
            out.append(path)
    return out


def _settled(db_path: Path) -> dict[str, str]:
    """`demo -> status`（done / skipped / error）：本次运行里"已经有结论"的。"""
    store = CurveStore(db_path)
    try:
        return store.settled_demos()
    finally:
        store.close()


def _write_summary(
    out_dir: Path,
    args: argparse.Namespace,
    *,
    elapsed: float,
    obstruction: Optional[dict[str, Any]] = None,
    supervised: bool = True,
    child_runs: int = 1,
) -> dict[str, Any]:
    """从 DB 重建 `summary.json`（父进程不加载模型，不持有逐份结果）。"""
    db_path = out_dir / "aim_curve.db"
    store = CurveStore(db_path)
    try:
        meta = store.get_meta()
        summary = store.summary()
        failed = [dict(r) for r in store.conn.execute(
            "SELECT demo, stage, error FROM demos WHERE status='error'"
        )]
        skipped = [dict(r) for r in store.conn.execute(
            "SELECT demo, stage, error FROM demos WHERE status='skipped'"
        )]
        libraries = [
            {"stage": lib.stage, "path": str(lib.path)}
            for lib in getattr(args, "libs", [])
        ]
        early = store.early_kills()
        summary["early_kills"] = len(early)
        summary["estimated_bytes_per_kill"] = (
            round(summary["db_bytes"] / summary["kills"], 1)
            if summary["kills"] else None
        )
        summary.update({
            "mode": "run",
            "library": libraries[0]["path"] if len(libraries) == 1 else str(args.library),
            "libraries": libraries,
            "out": str(out_dir),
            "model": meta.get("model"),
            "curve_owner": "victim",
            "curve_start_col": CURVE_START,
            "run_elapsed_s": round(elapsed, 1),
            #: 失败的（真的没算出来）；**不是** `skipped` —— 那是"阵容不是 10 人"。
            "failed_demos": failed,
            #: 阵容不是 10 人、AI 整场不做的 demo（模型只支持固定 5v5）。
            "skipped_demos": skipped,
            "supervised": supervised,
            "child_runs": child_runs,
            "obstruction": obstruction,
        })
        # 早杀也算进 skip_reasons（store.summary 已经按表统计了）
        write_json(out_dir / "summary.json", summary)
        n_early_csv = write_early_kills_csv(store, out_dir / "early_kills.csv")
    finally:
        store.close()

    print("\n" + "=" * 72, flush=True)
    print(f"完成：{summary['demos']} 份 demo / {summary['rounds']} 回合 / "
          f"{summary['kills']} 条对枪曲线", flush=True)
    if summary["demo_status"]:
        print(f"各场状态：{summary['demo_status']}", flush=True)
    if skipped:
        print(f"AI 不做（不是 10 人）：{len(skipped)} 份 -> "
              f"{', '.join(str(r['demo']) for r in skipped)}", flush=True)
    print(f"过滤：{summary['skips']} 条，原因 {summary['skip_reasons']}", flush=True)
    print(f"磁盘：DB {summary['db_bytes'] / 1024 / 1024:.2f} MiB，"
          f"平均 {summary['bytes_per_kill']} B/杀（曲线本身 {CURVE_FRAMES * 4} B）", flush=True)
    print(f"输出：{db_path}", flush=True)
    print(f"      {out_dir / 'summary.json'}", flush=True)
    print(f"      {out_dir / 'early_kills.csv'}（{n_early_csv} 条）", flush=True)
    print("=" * 72, flush=True)
    print_early(early)
    return summary


def run_all(files: list[Path], args: argparse.Namespace) -> int:
    """按批起子进程；一批里有一份把 GPU 弄坏，就换新进程接着跑剩下的。

    为什么不是"一份错就整批退出"：CUDA 的 device-side assert 是 sticky 的，同一个
    进程里之后**每一份**都会失败（实测第一份 11 人 demo 断言后，后面 6 份 10 人
    demo 全报同一个错，看起来像"每场都坏了"）。子进程隔离之后，一份坏数据只丢
    它自己。
    """
    out_dir = Path(args.out).expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    db_path = out_dir / "aim_curve.db"

    if args.overwrite:
        for suffix in ("", "-wal", "-shm"):
            p = db_path.with_name(db_path.name + suffix)
            if p.exists():
                p.unlink()

    if args.worker:
        # 子进程：只干活、只写 DB，汇总交给父进程。
        return _run_child(files, args)[0]

    if args.no_supervisor:
        code, info = _run_child(files, args)
        if code in (0, EXIT_POISON):
            _write_summary(
                out_dir, args,
                elapsed=float(info.get("elapsed") or 0.0),
                obstruction=info.get("obstruction"),
                supervised=False,
            )
        if code == EXIT_POISON:
            print("[poison] 这一份已记成 error；不加 --no-supervisor 时"
                  "父进程会自动换进程继续剩下的 demo", flush=True)
        return code

    pending = _pending(files, args, db_path)
    if not pending:
        print("[skip] 全部已算完（要从头重算：--overwrite / --no-resume）", flush=True)
        _write_summary(out_dir, args, elapsed=0.0)
        return 0

    chunk = max(1, int(args.batch_demos))
    t0 = time.perf_counter()
    runs = 0
    while pending:
        part, rest = pending[:chunk], pending[chunk:]
        runs += 1
        print(
            f"\n[batch {runs}] {len(part)} 份：{part[0].stem}"
            + ("" if len(part) == 1 else f" … {part[-1].stem}"),
            flush=True,
        )
        before = _settled(db_path)
        code = subprocess.call(
            _child_cmd(part, args), cwd=str(_REPO_ROOT), env=_child_env()
        )
        after = _settled(db_path)
        if code == EXIT_POISON:
            print("[poison] 上一批的 GPU context 已损坏：换新进程继续", flush=True)
        elif code != 0:
            print(f"[error] 子进程退出码 {code}：从下一份没结论的 demo 继续", flush=True)
        # 这一批里有结论的（done / skipped / error）不再试；子进程中途退出时**没跑到**
        # 的那几份必须放回队首 —— 它们没出错，只是没轮到。
        pending = [p for p in part if p.stem not in after] + rest
        if code != 0 and len(after) <= len(before):
            print(
                "[error] 子进程没留下任何结论就退出了，停止（避免死循环）。"
                "用 --no-supervisor 跑一遍看完整堆栈", flush=True,
            )
            _write_summary(out_dir, args, elapsed=time.perf_counter() - t0,
                           supervised=True, child_runs=runs)
            return 2

    _write_summary(
        out_dir, args,
        elapsed=time.perf_counter() - t0,
        supervised=True,
        child_runs=runs,
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="每个 CT↔T 击杀的 2 秒对枪胜率曲线（逐 tick，SQLite 输出）",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("--library", action="append", default=None,
                   metavar="[STAGE=]LIBRARY",
                   help="库目录（里面有 csz/*.csz）或单个 .csz；可重复。"
                        "多库时用 stage1=... 这样的前缀标 stage；"
                        "只给路径时从目录名里的 stage-N 推断。"
                        f"默认 {DEFAULT_LIBRARY}")
    p.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"),
                   help="输出目录（aim_curve.db / summary.json / early_kills.csv）")
    p.add_argument("--demo", action="append", default=None,
                   help="只跑匹配的 demo（glob，可多次给）")
    p.add_argument("--limit", type=int, default=None, help="最多跑几份 demo")
    p.add_argument("--dry-run", action="store_true",
                   help="只扫 csz 统计击杀 / 早杀 / 磁盘，不加载模型、不写 DB")
    p.add_argument("--overwrite", action="store_true",
                   help="删掉现有 DB 重算（默认断点续跑）")
    p.add_argument("--no-resume", action="store_true",
                   help="不跳过已算完的 demo（但保留 DB 里其它 demo）")
    p.add_argument("--weights", default=None, help="aim 权重（默认网页写死的那份）")
    p.add_argument("--config", default=None, help="权重旁边的 .yaml（默认自动找）")
    p.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    p.add_argument("--batch", type=int, default=16, help="一次前向吃几个窗口")
    p.add_argument("--exclude-utility", action="store_true",
                   help="额外去掉手雷 / 火 / 闪 / 烟 / 诱饵 击杀（C4 永远去掉）")
    p.add_argument("--no-obs-verify", action="store_true",
                   help="不抽检 .obs 缓存，直接复用（快；默认抽 5 帧和当前几何对拍）")
    p.add_argument("--write-obs", action="store_true",
                   help="现算的遮挡写回 <csz>.obs（默认不往用户库里写）")
    p.add_argument("--fail-fast", action="store_true", help="第一份失败就退出")
    p.add_argument("--batch-demos", type=int, default=8,
                   help="一个子进程一次跑几份 demo（GPU context 坏了只影响这一批）")
    p.add_argument("--no-supervisor", action="store_true",
                   help="不开子进程，全在本进程里跑（调试用；一份坏了会连坐后面所有份）")
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    return p


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    libs = parse_library_args(args.library)
    args.libs = libs
    args.library = " + ".join(lib.as_arg() for lib in libs)
    files: list[Path] = []
    stage_by_demo: dict[str, str] = {}
    for lib in libs:
        if not lib.path.exists():
            print(f"[error] 库不存在：{lib.path}", flush=True)
            return 2
        found = find_csz(lib.path)
        if not found:
            print(f"[error] {lib.path} 下没有 .csz", flush=True)
            return 2
        for path in found:
            old = stage_by_demo.get(path.stem)
            if old is not None and old != lib.stage:
                print(
                    f"[error] demo 撞名：{path.stem} 同时出现在 {old} 和 "
                    f"{lib.stage}；合并库要求 demo 文件名全局唯一",
                    flush=True,
                )
                return 2
            stage_by_demo[path.stem] = lib.stage
        files.extend(found)
    args.stage_by_demo = stage_by_demo
    files = filter_demos(files, args.demo, args.limit)
    if not files:
        print("[error] --demo / --limit 过滤后没有文件", flush=True)
        return 2

    if args.dry_run:
        summary = dry_run(files, args)
        out_dir = Path(args.out).expanduser()
        write_json(out_dir / "dry_run.json", summary)
        print("\n" + "=" * 72, flush=True)
        print(f"dry-run：{summary['demos']} 份 demo / {summary['rounds']} 回合 / "
              f"{summary['rounds_used']} 个有击杀的回合", flush=True)
        print(f"可算 {summary['kills']} 条；早杀 {summary['early_kills']} 条；"
              f"估计 DB ≈ {summary['estimated_db_mib']} MiB "
              f"（{summary['estimated_bytes_per_kill']} B/杀）", flush=True)
        print(f"跳过原因：{summary['skip_reasons']}", flush=True)
        if summary["failed"]:
            print(f"失败：{summary['failed']}", flush=True)
        print(f"报告：{out_dir / 'dry_run.json'}", flush=True)
        print("=" * 72, flush=True)
        # dry-run 也打印早杀明细：用户要的就是这个数
        print_early(summary.get("early_kills_detail") or [])
        return 0

    return run_all(files, args)


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("\n[interrupted] 已完成的 demo 都在 DB 里（断点续跑默认开）", flush=True)
        raise SystemExit(130)
