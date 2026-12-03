"""读 `spatial_prediction` 的 npz，抽成 `(x, y, map, team) → 0/1 标签` 的行 + 每图 256² 栅格。

一行 = 一个**活着的玩家**在一个采样帧上的位置。为什么是玩家而不是帧：

* 标签本来就是**逐玩家**的（`can_kill (K,10)`），按帧聚合就得先决定"这一帧算谁的"；
* 可视化要的是"站在这里的人有多大概率拿到击杀"，主语就是玩家；
* 一帧 10 个人里有 2~3 个是死的，死人行的位置列**不保证是 0**（见
  `tasks/spatial_prediction.py` 的 `ctx_player` 说明），混进来就是给地图原点灌负样本。

## 队伍：`ctx_player_team` 是第三个输入

`ctx_player_team (K,10)` 是 **0 = CT / 1 = T / -1 = 未知**（和 `constants.TEAM_TO_IDX` 一致），
死人也保留队伍。它**不是** `ctx_player` 里的某一列：第 15 列 `team` 是 `[0,1]` 的浮点，
`-1` 会被 clip 成 0，"未知"就和 CT 分不开了 —— 所以单独取这一份。

同一个物理位置，CT 站和 T 站是两件事（攻方的架点 / 守方的回防路线、谁有包点优势），
所以：

* **模型输入加一个队伍 embedding**，同一个主干学两张"站位图"；
* **交付两张概率图**（CT / T）；
* **"能走"只有一张**（两个队伍合并）—— 一个格子只要有人站过就算走过，和队伍无关。

实测这批数据里 `team == -1` 一行都没有（de_inferno 10,970 行全是 0/1），所以丢弃未知
队伍这条路走不到；留着判据是为了别的 demo。

## 坐标：`ctx_player` 的前两列已经是 `[0, 1]`

这是最容易搞错的一点。`tasks/aim.py::_SCALE`/`_BIAS` 在**写盘之前**已经把位置压到
`[0, 1]` 了：

    v01 = clip(v * 0.5 + 0.5, 0, 1)        # v = normalize_xyz() 之后，落在 [-1, 1]

所以 `ctx_player[..., 0:2]` **直接就是** `[0,1]²` 的归一化坐标，**不要**再乘 0.5 加 0.5。
`training/spatial_prediction` 和 `app/ai/features.py` 用的都是这个口径。

反解回世界坐标（Hammer 单位，`u = demo.x` / `v = demo.y`）：

    world_x = (x01 * 2 - 1) * MAP_RANGE_X + MAP_CENTER[map].x
    world_y = (y01 * 2 - 1) * MAP_RANGE_Y + MAP_CENTER[map].y

`MAP_RANGE` 是 **5000**（不是半宽）—— `normalize_xyz()` 除以的是 5000，所以整个
`[0,1]` 区间覆盖的是 `±5000`，即 10000 HU ≈ 254 m。这一点决定了第 2 步：

## 栅格：`[0,1]²` 切 256×256

    i = floor(x01 * 256)      # 列，0..255，x01 ∈ [i/256, (i+1)/256)
    j = floor(y01 * 256)      # 行，0..255，y01 ∈ [j/256, (j+1)/256)

数组下标是 **`[j, i]`（行 = y、列 = x）**，和 `numpy` 图像一样"第 0 行在最上"的排列方式
**不同**：这里 `j = 0` 是 `y01 = 0`，也就是地图的**下方**。想直接看出来就用

    plt.imshow(arr, origin="lower", extent=(0, 1, 0, 1))

这样 `+y` 朝上，和雷达小地图一致（雷达的 `v` 轴也是朝上的，见 `MapFrame.world_to_radar`）。

每个格子里的 `x01` 实际只落在 `[i/256, (i+1)/256)` 里，而一个格子 = 10000/256 ≈ **39 HU
≈ 1 m**，比人（半径 16 HU）大。所以"这个格子能不能走"= 训练数据里有没有人在里面站过，
是个**下界**：没人站过的格子不代表走不了，只是这批 demo 里没去过。

## 缓存

一个 256² 的 `counts` + `sums` 是 384 KB，行数才是大头（全量 24.2M 行 ≈ 300 MB）。
所以 `scan` 一次、落盘一份 npz（`x`/`y`/`counts`/`sums`），后面 `train` 只读缓存。
⚠ **`counts` / `sums` 是对全部行统计的，`x`/`y` 可能是下采样后的**（`max_rows_per_map`）：
栅格（"是否出现过"/经验均值）必须用全量，否则采样稀的地方会被误判成"走不了"。

## train 训练、valid+test 评估（不合并）

`spatial_prediction` 的原始数据切成 `train/ valid/ test/`，切法是**按整份 demo**（实测
14,994 份 demo 没有一个跨两个 split）。所以 valid/test 对训练来说是完全没见过的数据：

* **训练只用 train**（`data.splits`），交付的 `mask` / 经验均值 / 交付数组也**只基于
  train** —— 和"训练数据里出现过没有"这个定义一致；
* **泛化只用 valid+test**（`data.eval_splits`），它们不进 `mask`、不进经验均值、
  一行都不参与训练，只用来算 holdout 指标。
* 缓存因此分两种 `kind`：`{map}.npz`（train）和 `{map}.eval.npz`（eval）。

## 分组键 `grp` = demo 序号（内部 holdout 用）

没有 eval split 的话就得从 train 里切一刀，而**按行随机切是错的**：同一个回合里相邻
1 s 的帧几乎重合（标签还是 `can_kill` 这种区间内持续为真的量），同一回合的行摊在训练和
holdout 两边，AUC 会虚高到接近训练集。所以 `MapScan.grp` 存**文件名里的 demo 序号**
（`{map}_f{fi}_r{rid}_n{K}.npz` 的 `fi`；全局唯一、一个 demo 只属于一张图），
holdout 可以按它整份切（`train.holdout_by: demo`）。1 个 demo ≈ 21 个回合文件 ≈ 1.4 万行。
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np

from scripts.training_data._paths import REPO_ROOT
from scripts.training_data.constants import (
    MAP_CENTER,
    MAP_RANGE_X,
    MAP_RANGE_Y,
    MAP_TO_IDX,
    N_PLAYERS,
    TEAM_TO_IDX,
)
from training.aim.model import N_MAPS

from experiment.kill_position.tracking import progress

#: 栅格分辨率。改这里要同时清缓存（`counts` 是按 G 存的）。
GRID = 256

#: `map_id` ⇄ 地图名，顺序 = `constants.MAP_TO_IDX`（由 `sorted(MAP_CENTER)` 派生）。
MAP_NAMES: tuple[str, ...] = tuple(sorted(MAP_TO_IDX, key=MAP_TO_IDX.__getitem__))
assert len(MAP_NAMES) == N_MAPS

#: 队伍：**列序就是 `team` 列的取值**（`constants.TEAM_TO_IDX`：CT=0 / T=1，由该表
#: 的排序键派生，和 `MAP_NAMES` 一个写法）。未知（-1）的行在 scan 阶段就丢掉了，
#: 所以数组里只有这两档。
TEAM_NAMES: tuple[str, ...] = tuple(sorted(TEAM_TO_IDX, key=TEAM_TO_IDX.__getitem__))
N_TEAMS = len(TEAM_NAMES)
assert TEAM_NAMES == ("CT", "T"), TEAM_NAMES

#: 缓存格式版本：改 `counts` 的语义 / 栅格大小 / 队伍维就要 +1，否则会读回旧口径。
#: v2 = `counts` / `sums` 多了一个队伍维（`(2, G, G)`）。
#: v3 = 多了 `grp`（每行的 demo 序号，给分组 holdout 用）。
CACHE_VERSION = 3

#: 文件名 → demo 序号。`spatial_prediction` 写盘时的命名是
#: `{map}_f{fi}_r{rid}_n{K}.npz`（见 `tasks/spatial_prediction.py`），`fi` 是**全局**
#: demo 下标（实测 0..15711，跨地图不重复，一个 demo 只属于一张图）。
_DEMO_RE = re.compile(r"_f(\d+)_r\d+_n\d+\.npz$")

#: 文件名 → 采样帧数 `K`（只用来预估"全量多少行"，见 `scan_split` 的 `keep_p`）。
_NFRAMES_RE = re.compile(r"_n(\d+)\.npz$")

#: 每帧 10 个玩家里大约这么多是"活着且队伍已知"（实测 de_dust2 0.75 / de_cache 0.76）。
#: 只影响 `max_rows_per_map` 的抽样概率估计，不影响抽样本身的无偏性。
_KEEP_EST = 0.75

#: 可选的标签。全部是 `(K, 10)` 的逐玩家 0/1 —— 一个标签一个"这个位置的人会不会…"。
#:
#:     can_kill    这一帧之后他还会不会拿到击杀（默认 = 本实验的"可获得击杀"）
#:     next_kill   这一帧之后的**下一个**击杀者是不是他（比 can_kill 更"即时"）
#:     next_death  他会不会是这一帧之后**下一个**死的（想画"危险位置"就换这个）
#:     alive_end   他能不能活到回合结束（存活概率）
LABELS: tuple[str, ...] = ("can_kill", "next_kill", "next_death", "alive_end")

#: `radar/map.json` 里没有的地图（比如只解了 obj 的）在渲染时会退化成纯色底图。
RADAR_DIR = REPO_ROOT / "visualizer" / "static" / "assets" / "radar"


# ═══════════════════════════════════════════════════════════════════════════
# 竖标：从一个 npz 里取 (K,10) 的 0/1
# ═══════════════════════════════════════════════════════════════════════════


def label_matrix(z, label: str) -> np.ndarray:
    """`np.load()` 出来的对象 → `(K, 10)` bool。

    `next_kill` / `next_death` 在磁盘上是 `(K,)` 的 int8（11 类，10 = 没有下一次），
    这里摊成"是不是第 p 个人"。⚠ **不要把 10 当成一个人**：`10 == p` 恒 False，
    所以"没有下一次"天然落成全 0，不用特判。
    """
    if label in ("can_kill", "alive_end"):
        return np.asarray(z[label], dtype=bool)
    if label in ("next_kill", "next_death"):
        who = np.asarray(z[label], dtype=np.int64)                     # (K,)
        return who[:, None] == np.arange(N_PLAYERS)[None, :]           # (K,10)
    raise ValueError(f"未知标签 {label!r}，可选：{', '.join(LABELS)}")


def map_name_of_sample(path: Path) -> str:
    """`de_inferno_f0_r3_n97.npz` → `de_inferno`。只看文件名，不打开 npz。

    文件名里的地图前缀是 `tasks/spatial_prediction.py` 写盘时定的
    （`{map}_f{fi}_r{rid}_n{K}.npz`），所以是契约的一部分；真值仍以 npz 里的
    `map_id` 为准，`load_rows()` 会交叉核对。
    """
    return path.name.split("_f", 1)[0]


def demo_index(path: Path) -> int:
    """`de_inferno_f10005_r3_n97.npz` → `10005`（demo 序号，分组 holdout 的组键）。

    解析不出来就当 0 —— 一个文件一个组也比"按行随机"诚实（最坏情况是 holdout 更小），
    但正常数据一定带这个字段，所以只在有人改命名时才走这条路。
    """
    m = _DEMO_RE.search(path.name)
    return int(m.group(1)) if m else 0


# ═══════════════════════════════════════════════════════════════════════════
# 扫一遍样本目录
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class MapScan:
    """一张图的全部训练行 + 256² 栅格统计（**按队伍分开**）。"""

    name: str
    map_id: int
    #: `(N, 2)` float32，`[0, 1]` 的 x/y。可能已下采样（见模块 docstring）。
    x: np.ndarray
    #: `(N,)` float32 的 0/1 标签（float 省一次 cast，BCE 直接吃）。
    y: np.ndarray
    #: `(N,)` uint8 队伍：0 = CT / 1 = T（`-1` 的行在 scan 时已丢）。
    team: np.ndarray
    #: `(N,)` int32 每行的 demo 序号（分组 holdout 用；见模块 docstring 的 `grp` 一节）。
    grp: np.ndarray
    #: `(2, G, G)` uint32，**逐队伍**：每个格子里这一队有多少行。
    counts: np.ndarray
    #: `(2, G, G)` float32，逐队伍：每个格子里标签的和（`sums / counts` = 经验概率）。
    sums: np.ndarray
    #: 扫了多少个 npz（调试 / 记 meta 用）。
    n_files: int

    @property
    def grid(self) -> int:
        return int(self.counts.shape[-1])

    @property
    def n_rows(self) -> int:
        """进训练的行数（可能已下采样）。"""
        return int(self.x.shape[0])

    @property
    def counts_all(self) -> np.ndarray:
        """`(G, G)` 两队合并的格子行数 —— **"能不能走"只看这一张**。"""
        return self.counts.sum(axis=0)

    @property
    def sums_all(self) -> np.ndarray:
        return self.sums.sum(axis=0)

    @property
    def mask(self) -> np.ndarray:
        """`(G, G)` bool：训练数据有没有在这个格子里出现过（不分队伍）。"""
        return self.counts_all > 0

    def empirical(self, team: int | None = None) -> np.ndarray:
        """`(G, G)` 经验概率；`team=None` 是两队合并，否则只算那一队。"""
        if team is None:
            c, s = self.counts_all.astype(np.float64), self.sums_all
        else:
            c, s = self.counts[int(team)].astype(np.float64), self.sums[int(team)]
        return np.divide(s, np.maximum(c, 1.0), out=np.full(c.shape, np.nan), where=c > 0)


def load_rows(path: Path, label: str) -> tuple[int, np.ndarray, np.ndarray, np.ndarray,
                                               np.ndarray, int]:
    """一个 npz → `(map_id, x (M,2), y (M,), team (M,), grp (M,), n_unknown_team)`。

    只保留**活着且队伍已知**的玩家。只解 `ctx_player` / `ctx_player_mask` /
    `ctx_player_team` / 标签这四块，不碰 `obstruction` / `ctx_player_inv` 那些大块
    （npz 是 zip，成员是按需解压的）。
    """
    with np.load(path) as z:
        feat = np.asarray(z["ctx_player"][:, :, :2], dtype=np.float32)   # 已经是 [0,1]
        alive = np.asarray(z["ctx_player_mask"], dtype=bool)             # True = 活着
        team = np.asarray(z["ctx_player_team"], dtype=np.int8)           # 0=CT 1=T -1=?
        lab = label_matrix(z, label)
        map_id = int(np.asarray(z["map_id"]))
    alive = alive.reshape(-1)
    team = team.reshape(-1)
    keep = alive & (team >= 0) & (team < N_TEAMS)
    n_unknown = int((alive & (team < 0)).sum())
    x = feat.reshape(-1, 2)[keep]
    return (
        map_id,
        x,
        lab.reshape(-1)[keep].astype(np.float32),
        team[keep].astype(np.uint8),
        # 一个文件 = 一份 demo 的一个回合，所以整块行共享同一个组号。
        np.full(x.shape[0], demo_index(path), dtype=np.int32),
        n_unknown,
    )


def scan_split(
    split_dir: str | Path | Sequence[str | Path],
    *,
    grid: int = GRID,
    label: str = "can_kill",
    maps: Iterable[str] | None = None,
    max_rows_per_map: int = 0,
    threads: int = 8,
    limit_files: int | None = None,
    seed: int = 0,
    summary_tag: str = "训练",
    desc: str = "scan",
    verbose: bool = True,
) -> dict[str, MapScan]:
    """把一个（或几个）split 目录扫成 `{地图名: MapScan}`。

    Args:
        split_dir: 一个目录，或一组目录（`[train, valid, test]` 合起来扫，见模块
            docstring）。每个目录里都是一堆 `{map}_f{fi}_r{rid}_n{K}.npz`（**平铺**，
            不按图分子目录）。多目录时按给定顺序、目录内按文件名排序，结果与顺序无关。
        maps: 只跑这几张图（`None` = 目录里出现的全部）。
        max_rows_per_map: 每张图最多留多少**行**去训练（0 = 全留）。栅格统计始终用全量。
            注意它**不是**"扫完再裁"：每行按统一概率 `p` 抽，内存只留约 `p * 全量`，
            所以全量 157M 行的数据集也能在 64 GB 机器上跑（见实现里的 `keep_p`）。
        threads: 并行解压几个文件。瓶颈是 `np.load()` 的 zlib 解压 + 磁盘，
            zlib 会放 GIL，所以线程够用（不用多进程，省掉 Windows spawn 的麻烦）。
        limit_files: 只扫前 N 个文件（冒烟用；在按 `maps` 筛完之后截，多个目录时是
            全局前 N 个）。
        summary_tag: 每图汇总行里那个词（`训练` / `eval`），纯显示用。
        desc: 进度条的标题（`scan train` / `scan eval`）。
    """
    t0 = time.time()
    dirs = ([Path(split_dir)] if isinstance(split_dir, (str, Path))
            else [Path(p) for p in split_dir])
    if not dirs:
        raise ValueError("split_dir 是空的：至少要给一个目录")
    files: list[Path] = []
    for d in dirs:
        if not d.is_dir():
            raise FileNotFoundError(f"{d} 不是目录")
        got = sorted(d.glob("*.npz"))
        if verbose:
            print(f"    {d}  {len(got):>7} 个 npz", flush=True)
        if not got:
            print(f"    ⚠ {d} 是空的，跳过", flush=True)
        files.extend(got)
    if not files:
        raise FileNotFoundError(f"{', '.join(str(d) for d in dirs)} 下没有一个 *.npz")

    want = None if maps is None else set(maps)
    picked = [p for p in files if want is None or map_name_of_sample(p) in want]
    if not picked:
        raise ValueError(
            f"{', '.join(str(d) for d in dirs)} 里没有 "
            f"{sorted(want) if want else '任何'} 地图的样本；"
            f"目录里有：{sorted({map_name_of_sample(p) for p in files})}"
        )
    # `limit_files` 在**按图筛完之后**再截：否则 `maps=[de_inferno]` 配上
    # `limit_files=60` 会先截到 60 个 de_ancient 的文件，然后一张图都筛不出来。
    if limit_files:
        picked = picked[: int(limit_files)]

    # 每张图"全量会有多少行"的预估：文件名里的 `_n{K}` = 这个文件的采样帧数，
    # 一帧 10 个玩家，其中约 `_KEEP_EST` 比例活着且队伍已知。只用来定每文件保留概率，
    # 估偏了只影响最终行数（每行概率一致，抽样仍然无偏），不影响正确性。
    est_rows: dict[str, float] = {}
    for p in picked:
        m = _NFRAMES_RE.search(p.name)
        if m:
            est_rows[map_name_of_sample(p)] = (
                est_rows.get(map_name_of_sample(p), 0.0) + int(m.group(1)) * N_PLAYERS * _KEEP_EST
            )
    keep_p: dict[str, float] = {}
    for name, est in est_rows.items():
        keep_p[name] = 1.0 if not max_rows_per_map else min(
            1.0, float(max_rows_per_map) / max(est, 1.0)
        )
    if verbose and max_rows_per_map:
        print("    每图保留概率：" + "  ".join(
            f"{n} {keep_p[n]:.3f}" for n in sorted(keep_p)), flush=True)

    rows_x: dict[str, list[np.ndarray]] = {}
    rows_y: dict[str, list[np.ndarray]] = {}
    rows_t: dict[str, list[np.ndarray]] = {}
    rows_g: dict[str, list[np.ndarray]] = {}
    #: 逐图的**全量**栅格统计（`uint32` / `float32` 各 2×G² ≈ 512 KB，可以一直挂着）。
    acc: dict[str, list[np.ndarray]] = {}
    ids: dict[str, int] = {}
    n_files: dict[str, int] = {}
    n_unknown: dict[str, int] = {}
    rng = np.random.default_rng(seed)

    def take(path: Path) -> tuple[str, int, np.ndarray, np.ndarray, np.ndarray,
                                 np.ndarray, int]:
        name = map_name_of_sample(path)
        map_id, x, y, team, grp, n_bad = load_rows(path, label)
        if MAP_NAMES[map_id] != name:
            raise ValueError(f"{path.name}: 文件名说 {name}，npz 里的 map_id 说是 {MAP_NAMES[map_id]}")
        return name, map_id, x, y, team, grp, n_bad

    # 有界窗口 + 按提交顺序取结果：栅格统计的顺序无关，但**行**的顺序要可复现，
    # 否则 `max_rows_per_map` 的抽样在不同线程数下选到不同的行。
    window = max(1, int(threads)) * 8
    pending: dict[int, Future] = {}
    done = 0
    flat_n = grid * grid
    bar = progress(len(picked), desc, unit="file")

    def drain(idx: int) -> None:
        nonlocal done
        name, map_id, x, y, team, grp, n_bad = pending.pop(idx).result()
        ids[name] = map_id
        n_files[name] = n_files.get(name, 0) + 1
        n_unknown[name] = n_unknown.get(name, 0) + n_bad

        # ① 栅格统计：用**全量**行（抽样之前），否则稀的地方会被误判成"没走过"。
        if name not in acc:
            acc[name] = [np.zeros((N_TEAMS, flat_n), dtype=np.uint32),
                         np.zeros((N_TEAMS, flat_n), dtype=np.float32)]
        counts, sums = acc[name]
        if x.shape[0]:
            i, j = cell_of(x[:, 0], x[:, 1], grid)
            flat = j.astype(np.int64) * grid + i
            for t in range(N_TEAMS):
                sel = team == t
                counts[t] = counts[t] + np.bincount(flat[sel], minlength=flat_n)
                sums[t] = sums[t] + np.bincount(flat[sel], weights=y[sel].astype(np.float64),
                                                minlength=flat_n)

        # ② 训练行：整个文件按同一个概率抽，所以每一行被留下的概率都等于 `keep_p`。
        p = keep_p.get(name, 1.0)
        if p < 1.0 and x.shape[0]:
            m = int(rng.binomial(x.shape[0], p))
            if m == 0:
                x = x[:0]
            else:
                sel = rng.choice(x.shape[0], size=m, replace=False)
                sel.sort()                                   # 保持文件内顺序
                x, y, team, grp = x[sel], y[sel], team[sel], grp[sel]
        rows_x.setdefault(name, []).append(x)
        rows_y.setdefault(name, []).append(y)
        rows_t.setdefault(name, []).append(team)
        rows_g.setdefault(name, []).append(grp)
        done += 1
        bar.update(1)
        if done % 200 == 0:                              # 每次都 set_postfix 太费
            bar.set_postfix_str(f"{name} {done}/{len(picked)}")

    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as pool:
        nxt = 0
        while nxt < len(picked) or pending:
            while nxt < len(picked) and len(pending) < window:
                pending[nxt] = pool.submit(take, picked[nxt])
                nxt += 1
            drain(min(pending))
    bar.close()

    out: dict[str, MapScan] = {}
    for name in sorted(acc):
        if rows_x.get(name):
            x = np.concatenate(rows_x.pop(name), axis=0)
            y = np.concatenate(rows_y.pop(name), axis=0)
            team = np.concatenate(rows_t.pop(name), axis=0)
            grp = np.concatenate(rows_g.pop(name), axis=0)
        else:
            x = np.zeros((0, 2), dtype=np.float32)
            y = np.zeros((0,), dtype=np.float32)
            team = np.zeros((0,), dtype=np.uint8)
            grp = np.zeros((0,), dtype=np.int32)
        if x.shape[0] == 0:
            print(f"    ⚠ {name}: 有数据但一行训练行都没留下（max_rows_per_map="
                  f"{max_rows_per_map} 太小），只留栅格统计", flush=True)
        counts, sums = acc.pop(name)
        out[name] = MapScan(
            name=name, map_id=int(ids[name]), x=np.ascontiguousarray(x),
            y=np.ascontiguousarray(y), team=np.ascontiguousarray(team.astype(np.uint8)),
            grp=np.ascontiguousarray(grp.astype(np.int32)),
            counts=counts.reshape(N_TEAMS, grid, grid),
            sums=sums.reshape(N_TEAMS, grid, grid), n_files=int(n_files[name]),
        )
        if verbose:
            walk = int((counts.reshape(N_TEAMS, grid, grid).sum(axis=0) > 0).sum())
            n_t = counts.reshape(N_TEAMS, grid, grid).sum(axis=(1, 2))
            rate = [float(sums[t].sum() / max(n_t[t], 1)) for t in range(N_TEAMS)]
            bad = n_unknown.get(name, 0)
            print(f"    {name:<12} {n_files[name]:>6} 文件 {len(np.unique(grp)):>5} demo  "
                  f"{summary_tag} {x.shape[0]:>10,} 行  全量 {int(n_t.sum()):>10,} 行  "
                  f"格子(合并) {walk:>5}/{flat_n}  "
                  f"CT {int(n_t[0]):>9,} P={rate[0]:.3f} / T {int(n_t[1]):>9,} P={rate[1]:.3f}"
                  + (f"  丢未知队伍 {bad} 行" if bad else ""), flush=True)
    if verbose:
        print(f"  扫完 {len(out)} 张图，用时 {time.time() - t0:.0f}s", flush=True)
    return out


def cell_of(x01: np.ndarray, y01: np.ndarray, grid: int = GRID) -> tuple[np.ndarray, np.ndarray]:
    """`[0,1]` 的 x/y → 格子下标 `(i, j)`；1.0 贴到最后一格（不越界）。"""
    i = np.clip((x01 * grid).astype(np.int32), 0, grid - 1)
    j = np.clip((y01 * grid).astype(np.int32), 0, grid - 1)
    return i, j


def cell_centers(grid: int = GRID) -> tuple[np.ndarray, np.ndarray]:
    """每个格子的中心 `[0,1]` 坐标 `(xc (G,), yc (G,))`，给推理时喂模型用。"""
    c = (np.arange(grid, dtype=np.float32) + 0.5) / grid
    return c, c


# ═══════════════════════════════════════════════════════════════════════════
# 缓存
# ═══════════════════════════════════════════════════════════════════════════


def cache_path(cache_dir: str | Path, label: str, name: str, kind: str = "train") -> Path:
    """缓存文件路径。`kind="train"` 是训练 split，`kind="eval"` 是 valid+test。

    两个 kind 分开存，是因为它们回答的问题不同：train 侧决定 `mask` / 经验均值 / 训练行，
    eval 侧**只**用来算泛化指标，一行都不参与训练，也不进 `mask`。
    """
    tail = "" if kind == "train" else f".{kind}"
    return Path(cache_dir) / f"v{CACHE_VERSION}" / label / f"{name}{tail}.npz"


def save_scan(cache_dir: str | Path, label: str, scan: MapScan,
              kind: str = "train") -> Path:
    path = cache_path(cache_dir, label, scan.name, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        x=scan.x, y=scan.y, team=scan.team, grp=scan.grp,
        counts=scan.counts, sums=scan.sums,
        n_files=np.int32(scan.n_files), map_id=np.int8(scan.map_id),
    )
    return path


def load_scan(cache_dir: str | Path, label: str, name: str,
              kind: str = "train") -> MapScan:
    path = cache_path(cache_dir, label, name, kind)
    if not path.is_file():
        raise FileNotFoundError(
            f"没有 {path}；先跑一遍 scan：\n"
            f"  python -m experiment.kill_position.run scan -c <config.yaml>"
        )
    with np.load(path) as z:
        counts = np.asarray(z["counts"])
        if counts.ndim != 3 or counts.shape[0] != N_TEAMS:
            raise ValueError(
                f"{path} 的 counts 形状是 {counts.shape}，期望 ({N_TEAMS}, G, G) ——"
                f" 这是 v1（没分队伍）的缓存，删掉重扫"
            )
        if "grp" not in z.files:
            raise ValueError(
                f"{path} 是 v2 缓存（没有 `grp`），分组 holdout 用不了。"
                f" 删掉 {Path(cache_dir) / f'v{CACHE_VERSION}'} 重扫（scan 会重写）"
            )
        return MapScan(
            name=name, map_id=int(z["map_id"]), x=np.asarray(z["x"]), y=np.asarray(z["y"]),
            team=np.asarray(z["team"]).astype(np.uint8),
            # v3 之前没有 `grp`：宁可让旧缓存报错，也不要悄悄退化成"按行 holdout"
            # 给一个虚高的 AUC。
            grp=np.asarray(z["grp"]).astype(np.int32),
            counts=counts, sums=np.asarray(z["sums"]), n_files=int(z["n_files"]),
        )


# ═══════════════════════════════════════════════════════════════════════════
# 坐标系：`[0,1]²` ⇄ 世界坐标 ⇄ 雷达图像素
# ═══════════════════════════════════════════════════════════════════════════


def radar_table() -> dict:
    """`visualizer/static/assets/radar/map.json`（和网页 / `app/radar.py` 同一份）。"""
    path = RADAR_DIR / "map.json"
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass(frozen=True)
class MapFrame:
    """一张图的三套坐标之间的换算：`[0,1]²` ⇄ 世界（HU）⇄ 雷达像素。

    `[0,1]² → 世界` 用 `scripts.training_data.constants` 的 `MAP_CENTER` / `MAP_RANGE`
    （和 `normalize_xyz()` 严格互逆）；`世界 → 雷达像素` 用 `radar/map.json` 的
    `pos_x` / `pos_y` / `scale`，也就是 `app/radar.py::MapRadar.world_to_px`：

        px = (x - pos_x) / scale          # 图像列
        py = (pos_y - y) / scale          # 图像行（+y 朝上，所以行是倒的）

    两条链条都只依赖那些**已存在的**表，不在这里另写一份常数。
    """

    name: str
    map_id: int
    center: tuple[float, float]
    range_x: float
    range_y: float
    pos_x: float
    pos_y: float
    scale: float
    size: int
    image: str | None

    # ── [0,1] ⇄ 世界 ──────────────────────────────────────────────────────
    def cell_to_world(self, x01, y01):
        cx, cy = self.center
        wx = (np.asarray(x01, dtype=np.float64) * 2.0 - 1.0) * self.range_x + cx
        wy = (np.asarray(y01, dtype=np.float64) * 2.0 - 1.0) * self.range_y + cy
        return wx, wy

    def world_to_cell(self, wx, wy):
        cx, cy = self.center
        x01 = (np.asarray(wx, dtype=np.float64) - cx) / (2.0 * self.range_x) + 0.5
        y01 = (np.asarray(wy, dtype=np.float64) - cy) / (2.0 * self.range_y) + 0.5
        return x01, y01

    # ── 世界 ⇄ 雷达像素 ───────────────────────────────────────────────────
    def world_to_radar(self, wx, wy):
        px = (np.asarray(wx, dtype=np.float64) - self.pos_x) / self.scale
        py = (self.pos_y - np.asarray(wy, dtype=np.float64)) / self.scale
        return px, py

    def radar_to_world(self, px, py):
        wx = self.pos_x + np.asarray(px, dtype=np.float64) * self.scale
        wy = self.pos_y - np.asarray(py, dtype=np.float64) * self.scale
        return wx, wy

    # ── 栅格 ⇄ 雷达画布 ───────────────────────────────────────────────────
    def cell_to_radar(self, x01, y01):
        return self.world_to_radar(*self.cell_to_world(x01, y01))

    def radar_cells(self, grid: int = GRID) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """雷达画布每个**像素**落在哪个格子里（渲染用反查表）。

        Returns:
            `(i, j, ok)`，都是 `(size, size)`；`ok = False` 表示这个像素落在
            `[0,1]²` 之外（`[0,1]²` 只有 ±5000 HU，比大多数地图的雷达范围小不了太多，
            但边缘仍可能出界）。
        """
        s = self.size
        px = (np.arange(s, dtype=np.float64) + 0.5)[None, :]         # (1, s) 列
        py = (np.arange(s, dtype=np.float64) + 0.5)[:, None]         # (s, 1) 行
        wx = self.pos_x + px * self.scale                            # (1, s)
        wy = self.pos_y - py * self.scale                            # (s, 1)
        wx, wy = np.broadcast_arrays(wx, wy)                         # 都摊成 (s, s)
        x01, y01 = self.world_to_cell(wx, wy)
        i = np.floor(x01 * grid).astype(np.int64)
        j = np.floor(y01 * grid).astype(np.int64)
        ok = (i >= 0) & (i < grid) & (j >= 0) & (j < grid)
        return np.clip(i, 0, grid - 1), np.clip(j, 0, grid - 1), ok


_FRAMES: dict[str, MapFrame] = {}


def map_frame(name: str, table: dict | None = None) -> MapFrame:
    """`MapFrame`（按图名缓存）。地图不在 `MAP_CENTER` 里直接报错。"""
    if name in _FRAMES:
        return _FRAMES[name]
    if name not in MAP_CENTER:
        raise KeyError(f"{name!r} 不在 constants.MAP_CENTER 里（{', '.join(MAP_NAMES)}）")
    info = (table if table is not None else radar_table()).get(name) or {}
    if not info:
        raise KeyError(
            f"{name!r} 没有雷达底图（{RADAR_DIR / 'map.json'} 里没有这一项）。"
            f" 要么补 assets，要么先只跑非渲染的 stage。"
        )
    cx, cy, _cz = MAP_CENTER[name]
    frame = MapFrame(
        name=name,
        map_id=MAP_TO_IDX[name],
        center=(float(cx), float(cy)),
        range_x=float(MAP_RANGE_X),
        range_y=float(MAP_RANGE_Y),
        pos_x=float(info["pos_x"]),
        pos_y=float(info["pos_y"]),
        scale=float(info["scale"]),
        size=int(info.get("width") or info.get("height") or 1024),
        image=info.get("image"),
    )
    _FRAMES[name] = frame
    return frame


def radar_rgba(frame: MapFrame) -> np.ndarray:
    """雷达底图 `(size, size, 4)` uint8 RGBA（透明的外围已经压在深色底板上）。

    和 `app/radar.py::_load_staged_radar` 一样：先 alpha-composite 到
    `(10, 14, 20)` 的底板上，再当不透明图用。
    """
    from PIL import Image

    if not frame.image:
        raise FileNotFoundError(f"{frame.name} 没有底图文件名")
    src = Image.open(RADAR_DIR / frame.image).convert("RGBA")
    if src.size != (frame.size, frame.size):
        src = src.resize((frame.size, frame.size), Image.LANCZOS)
    plate = Image.new("RGBA", src.size, (10, 14, 20, 255))
    return np.asarray(Image.alpha_composite(plate, src))
