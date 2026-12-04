"""读 `tasks/aim.py` 的 npz，一行 = **一帧**：击杀者和受害者各自在这一帧的位置。

## 一行 = 一帧

一份 npz 是一条 257 帧（4 s）的轨迹，窗口终点是**受害者死前最后一个活帧**（见
`tasks/aim.py` 的 `LOOKBACK` / `last_alive`），击杀就发生在那一帧。现在**每一帧都出一行**：

    killer  (x, y) = ctx_player[t, a, 0:2]      a = 这一对的 A（击杀者）槽位
    victim  (x, y) = ctx_player[t, v, 0:2]      v = 这一对的 B（受害者）槽位
    t = 0 … T-1                                  （T = 257，全样本同长）

A / B 的**槽位沿窗口恒定**：`aim.py` 造数时要求两人在整段窗口里都活着
（`rr.alive[a, win].all() and rr.alive[v, win].all()`），而 `Round.mask()` 把
`ctx_player_mask[:, a]` 恒写成 1、`[:, v]` 恒写成 2。所以一个文件里只要认一次人，位置逐帧
取；`load_pair()` 把这条契约核对一遍 —— 不是就直接报错，不静默跳过（静默跳过会把"数据写错"
伪装成"这一帧没有击杀"，而这两件事的修法完全不同）。

## 为什么用整条轨迹

**好处是覆盖**。只看最后一帧时，一个文件只贡献"击杀发生的那一对位置"；整条轨迹贡献 `T` 对，
位置沿着两个人的走位铺开 —— 拐角、门框、掩体后、架点，全是"有人走过的地方"。旧口径最难受
的毛病是稀疏区域纯外推（de_dust2 的 T 家一带占 20% 的可走格子、只占 1.2% 的样本），整条
轨迹直接把这个比例补回来。6 张图 187,769 个文件 → **4,826 万行**（旧口径 18.8 万行）。

**代价是标签变噪**。每一行的标签恒为 1（"A 是击杀者"），但 `t` 离击杀越远，"A 站的位置比
B 占优"这件事就越弱：第 0 帧只是两个人从各自的出生点往交战区走，谁的站位更好还没定。所以
交付指标除了整体 acc，还按 **`lag = t − (T−1)`**（离击杀还有多少帧，击杀当帧 = 0）分桶，
看准确率随"离击杀多远"怎么变（`train.evaluate` 的 `by_lag`）。

⚠ 同一份数据里 `T` 行高度相关，**不能**把 4,826 万当独立样本算标准误 —— 独立单位仍然是
18.8 万次击杀。

## 坐标已经是 `[0, 1]`

`tasks/aim.py::_SCALE` / `_BIAS` 在**写盘之前**就把位置压到 `[0,1]` 了：

    v01 = clip(normalize_xyz(v) * 0.5 + 0.5, 0, 1)     # normalize_xyz 落在 [-1, 1]

所以 `ctx_player[..., 0:2]` 直接就是归一化坐标，**不要再乘 0.5 加 0.5**。反解回世界坐标：

    world_x = (x01 * 2 - 1) * 5000 + MAP_CENTER[map].x

`[0,1]` 覆盖 ±5000 HU（`MAP_RANGE` 是 5000，不是半宽），即 10000 HU ≈ 254 m。

## 队伍从 `ctx_player` 的第 14 列读

aim 的 npz **没有**单独的 `ctx_player_team`（那是 spatial_prediction 的字段）。队伍在
`AIM_FEATURES` 里是第 15 列（下标 `TEAM_COL = 14`），是一个**沿时间恒定的常量列**
（CT = 0 / T = 1），所以取最后一帧就等于取整个回合。aim.py 已经滤掉了团队击杀和自杀，
所以一对里两个人的队伍必然不同 —— 这条由 `load_pair()` 直接核对，不靠假设。

**模型不吃这一列**（一片场，见 `model.py`）。它只用在三处：核对配对、算"只看队伍"的基线、
把 eval 指标按杀手队伍拆开。

## 栅格：`[0,1]²` 切 1024×1024

    i = floor(x01 * 1024)      # 列，x01 ∈ [i/1024, (i+1)/1024)
    j = floor(y01 * 1024)      # 行

数组下标是 **`[j, i]`（行 = y、列 = x）**，`j = 0` 是地图下方（`origin="lower"`）。
一格 = 10000/1024 ≈ **9.8 HU ≈ 0.25 m**，比人（半径 16 HU）小得多，所以图上看到的就是
模型连续场本身。

## "能不能走"看雷达底图

交付的 `mask` **不是**数据覆盖（那样在 0.25 m 的格子上全是碎点），而是
`visualizer/static/assets/radar/*.png` 里 `alpha ≥ RADAR_BG_ALPHA` 的像素落到的格子：

    mask = 雷达底图上"画实了"的格子        # `walkable_from_radar`

阈值取 128（半透明）而不是 0，是为了去掉底图上那层装饰点阵（de_mirage 背景上有
alpha 20~78 的格点）。代价是**掩体（箱子、矮墙）也算可走** —— 对这个实验无所谓：`mask`
只用来裁可视化的底色，不是碰撞体。好处是它**没有碎点**，也不会因为某个角落没人站过
就挖掉一块真能走的地方。

## 缓存

`scan` 一次，每张图落一个 npz（`k (M,2)` / `v (M,2)` / `kteam (N,)` / `vteam (N,)` /
`frames (N,)` / `map_id` / `n_files`），`M` = 所有帧的行数、`N` = 文件数。
**`k` / `v` 是展平的**（按文件顺序把每条的 `T` 帧接起来）：`T` 不是硬保证 —— 回合太短时
`window_before` 会截短窗口（见 `aim.py` 的"如果 `i1` 太靠前"那段），存不成 `(N, T, 2)`
的方阵。6 张图合计 **≈ 780 MB**（float32，位置本身压不动，用不压缩的 `savez`）。

`train` / `export` 只读缓存，不再碰那 18.8 万个 npz。
"""

from __future__ import annotations

import json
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
    TEAM_TO_IDX,
)
from training.aim.model import N_MAPS

from experiment.aim_advantage.tracking import progress

#: 栅格分辨率（`[0,1]²` 切成 grid × grid）。1024 → 每格 ≈ 9.8 HU ≈ 0.25 m。
GRID = 1024

#: `map_id` ⇄ 地图名，顺序 = `constants.MAP_TO_IDX`（由 `sorted(MAP_CENTER)` 派生）。
MAP_NAMES: tuple[str, ...] = tuple(sorted(MAP_TO_IDX, key=MAP_TO_IDX.__getitem__))
assert len(MAP_NAMES) == N_MAPS, (len(MAP_NAMES), N_MAPS)

#: 队伍：列序就是 `team` 列的取值（`constants.TEAM_TO_IDX`：CT = 0 / T = 1）。
TEAM_NAMES: tuple[str, ...] = tuple(sorted(TEAM_TO_IDX, key=TEAM_TO_IDX.__getitem__))
N_TEAMS = len(TEAM_NAMES)
assert TEAM_NAMES == ("CT", "T"), TEAM_NAMES

#: `ctx_player` 最后一维里 `team` 常量列的下标（`AIM_FEATURES` 的第 15 列）。
TEAM_COL = 14
#: `ctx_player_mask` 的取值里 A（击杀者）/ B（受害者）那两档（和 `tasks/aim.py` 一致）。
MASK_ATK = 1
MASK_TGT = 2

#: 缓存格式版本：改行的含义 / 缓存里的字段就要 +1（v2：一行 = 一帧，`k`/`v` 展平）。
CACHE_VERSION = 2

#: `radar/map.json` 和底图所在目录（和网页 / `app/radar.py` 同一份）。
RADAR_DIR = REPO_ROOT / "visualizer" / "static" / "assets" / "radar"


# ═══════════════════════════════════════════════════════════════════════════
# 逐帧位置
# ═══════════════════════════════════════════════════════════════════════════


@dataclass
class PairScan:
    """一张图的全部击杀对，**逐帧展平**：`k` 是击杀者的位置、`v` 是受害者的。

    `k` / `v` 是 `(M, 2)`（`M` = 所有帧的行数），按文件顺序把每条的 `T` 帧接起来；
    `kteam` / `vteam` / `frames` 是 `(N,)`（`N` = 文件数 = 击杀数）。
    """

    name: str
    map_id: int
    #: `(M, 2)` float32，`[0, 1]` 的杀手坐标（逐帧）。
    k: np.ndarray
    #: `(M, 2)` float32，`[0, 1]` 的受害者坐标（逐帧）。
    v: np.ndarray
    #: `(N,)` uint8：0 = CT / 1 = T。**按文件**，不是按帧。
    kteam: np.ndarray
    vteam: np.ndarray
    #: `(N,)` int32：每个文件的帧数（正常 257；回合太短时 `aim.py` 会截短窗口）。
    frames: np.ndarray
    #: 扫了多少个 npz（每个文件恰好一条击杀，除非被 `load_pair` 判死）。
    n_files: int

    @property
    def n_pairs(self) -> int:
        """击杀对数 = 文件数。"""
        return int(self.kteam.shape[0])

    @property
    def n_rows(self) -> int:
        """训练行数 = 所有帧。"""
        return int(self.k.shape[0])

    @property
    def last_rows(self) -> np.ndarray:
        """每条击杀**最后一帧**（= 击杀瞬间）的行号 `(N,)`。"""
        return np.cumsum(self.frames, dtype=np.int64) - 1

    @property
    def ct_kill_share(self) -> float:
        """击杀者是 CT 的比例。整批数据里 CT/T 的击杀数并不对半，这是真实的先验。"""
        return float((self.kteam == 0).mean()) if self.n_pairs else float("nan")


def map_name_of_sample(path: Path) -> str:
    """`de_inferno_f0_r3_k002.npz` → `de_inferno`。只看文件名，不打开 npz。"""
    return path.name.split("_f", 1)[0]


def load_pair(path: Path) -> tuple[int, np.ndarray, np.ndarray, int, int]:
    """一个 npz → `(map_id, killer (T,2), victim (T,2), killer team, victim team)`。

    整段窗口**逐帧**取位置（npz 成员整体解压，见模块 docstring）。

    三件事是 `tasks/aim.py` 的写盘契约，这里逐条核对，不是就报错：
    ① 最后一帧里 A / B 各一个；② 这两个槽位沿**整个窗口**都是 1 / 2（`Round.mask()`
    逐帧写死，靠的是"两人在窗口内都活着"）；③ 队伍列沿窗口恒定、且两人不同队。
    静默跳过会把"数据写错"伪装成"这一帧没有击杀"，而这两件事的修法完全不同。
    """
    with np.load(path) as z:
        arr = np.asarray(z["ctx_player"], dtype=np.float32)          # (T, 10, 20)，全在 [0,1]
        who = np.asarray(z["ctx_player_mask"])                        # (T, 10) 0/1/2/3
        map_id = int(np.asarray(z["map_id"]))

    a = np.flatnonzero(who[-1] == MASK_ATK)
    v = np.flatnonzero(who[-1] == MASK_TGT)
    if a.size != 1 or v.size != 1:
        raise ValueError(
            f"{path.name}: 最后一帧的 mask 里 A = {a.size} 个、B = {v.size} 个，"
            f"期望各 1 个（mask = {who[-1].tolist()}）"
        )
    ia, iv = int(a[0]), int(v[0])
    if not (who[:, ia] == MASK_ATK).all() or not (who[:, iv] == MASK_TGT).all():
        raise ValueError(
            f"{path.name}: A/B 的槽位沿窗口变了（A 列 {np.unique(who[:, ia]).tolist()}、"
            f"B 列 {np.unique(who[:, iv]).tolist()}）；aim.py 保证两人整段窗口都活着"
        )
    team = np.rint(arr[-1, :, TEAM_COL]).astype(np.int64)             # (10,)
    ta, tv = int(team[ia]), int(team[iv])
    if ta == tv:
        raise ValueError(f"{path.name}: A/B 同队（team = {ta}），aim.py 本该滤掉团队击杀")
    if not (np.all(arr[:, ia, TEAM_COL] == ta) and np.all(arr[:, iv, TEAM_COL] == tv)):
        raise ValueError(
            f"{path.name}: 队伍列沿窗口变了（A {np.unique(arr[:, ia, TEAM_COL]).tolist()}、"
            f"B {np.unique(arr[:, iv, TEAM_COL]).tolist()}）；它该是常量列"
        )
    return (map_id, np.ascontiguousarray(arr[:, ia, :2]), np.ascontiguousarray(arr[:, iv, :2]),
            ta, tv)


def scan_split(
    split_dir: str | Path | Sequence[str | Path],
    *,
    maps: Iterable[str] | None = None,
    threads: int = 16,
    limit_files: int | None = None,
    desc: str = "scan",
    verbose: bool = True,
) -> dict[str, PairScan]:
    """把一个（或几个）split 目录扫成 `{地图名: PairScan}`。

    Args:
        split_dir: 一个目录，或一组目录（`[valid, test]` 合起来扫成一份 eval）。
            每个目录里都是一堆 `{map}_f{fi}_r{rid}_k{n}.npz`（**平铺**，不按图分子目录）。
        maps: 只跑这几张图（`None` = 目录里出现的全部）。
        threads: 并行解压几个文件。瓶颈是 zlib 解压 + 磁盘，zlib 会放 GIL，线程就够
            （不用多进程，省掉 Windows spawn）。
        limit_files: 只扫前 N 个文件（按图筛完之后截；冒烟用）。
        desc: 进度条标题（`scan train` / `scan eval`）。
    """
    t0 = time.time()
    dirs = ([Path(split_dir)] if isinstance(split_dir, (str, Path))
            else [Path(p) for p in split_dir])
    if not dirs:
        raise ValueError("split_dir 是空的：至少要给一个目录")
    files: list[Path] = []
    for d in dirs:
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
            f"{', '.join(str(d) for d in dirs)} 里没有 {sorted(want) if want else '任何'} 地图的"
            f"样本；目录里有：{sorted({map_name_of_sample(p) for p in files})}"
        )
    if limit_files:
        picked = picked[: int(limit_files)]

    rows: dict[str, list[tuple[np.ndarray, np.ndarray, int, int]]] = {}
    ids: dict[str, int] = {}
    n_files: dict[str, int] = {}

    def take(path: Path) -> tuple[str, int, np.ndarray, np.ndarray, int, int]:
        name = map_name_of_sample(path)
        map_id, k, v, ta, tv = load_pair(path)
        if MAP_NAMES[map_id] != name:
            raise ValueError(
                f"{path.name}: 文件名说 {name}，npz 里的 map_id 说是 {MAP_NAMES[map_id]}"
            )
        return name, map_id, k, v, ta, tv

    # 有界窗口 + 按提交顺序取结果：一行只有一个样本，内存不是问题，但一次 submit 28 万个
    # Future 也没必要（而且顺序会乱）。
    window = max(1, int(threads)) * 8
    pending: dict[int, Future] = {}
    bar = progress(len(picked), desc, unit="file")

    def drain(idx: int) -> None:
        name, map_id, k, v, ta, tv = pending.pop(idx).result()
        ids[name] = map_id
        n_files[name] = n_files.get(name, 0) + 1
        rows.setdefault(name, []).append((k, v, ta, tv))
        bar.update(1)

    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as pool:
        nxt = 0
        while nxt < len(picked) or pending:
            while nxt < len(picked) and len(pending) < window:
                pending[nxt] = pool.submit(take, picked[nxt])
                nxt += 1
            drain(min(pending))
    bar.close()

    out: dict[str, PairScan] = {}
    for name in sorted(rows):
        got = rows[name]
        scan = PairScan(
            name=name,
            map_id=int(ids[name]),
            k=np.ascontiguousarray(np.concatenate([r[0] for r in got])),
            v=np.ascontiguousarray(np.concatenate([r[1] for r in got])),
            kteam=np.array([r[2] for r in got], dtype=np.uint8),
            vteam=np.array([r[3] for r in got], dtype=np.uint8),
            frames=np.array([r[0].shape[0] for r in got], dtype=np.int32),
            n_files=int(n_files[name]),
        )
        out[name] = scan
        if verbose:
            print(
                f"    {scan.name:<12} {scan.n_files:>7} 文件  {scan.n_rows:>10,} 帧  "
                f"CT 击杀 {100.0 * scan.ct_kill_share:5.1f}%",
                flush=True,
            )
    if verbose:
        print(f"  扫完 {len(out)} 张图 / {sum(s.n_pairs for s in out.values()):,} 对击杀 / "
              f"{sum(s.n_rows for s in out.values()):,} 行，用时 {time.time() - t0:.0f}s",
              flush=True)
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


def cache_path(cache_dir: str | Path, split: str, name: str) -> Path:
    """缓存文件路径。`split` 是数据目录名（`train` / `eval`），分开存就不会混。"""
    return Path(cache_dir) / f"v{CACHE_VERSION}" / split / f"{name}.npz"


def save_scan(cache_dir: str | Path, split: str, scan: PairScan) -> Path:
    """**不压缩**：位置是随机浮点，zlib 压不动，只会白白多花几十秒。"""
    path = cache_path(cache_dir, split, scan.name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        path,
        k=scan.k, v=scan.v, kteam=scan.kteam, vteam=scan.vteam, frames=scan.frames,
        map_id=np.int8(scan.map_id), n_files=np.int32(scan.n_files),
    )
    return path


def load_scan(cache_dir: str | Path, split: str, name: str) -> PairScan:
    path = cache_path(cache_dir, split, name)
    if not path.is_file():
        raise FileNotFoundError(
            f"没有 {path}；先跑一遍 scan：\n"
            f"  python -m experiment.aim_advantage.run scan -c <config.yaml>"
        )
    with np.load(path) as z:
        return PairScan(
            name=name,
            map_id=int(z["map_id"]),
            k=np.asarray(z["k"], dtype=np.float32),
            v=np.asarray(z["v"], dtype=np.float32),
            kteam=np.asarray(z["kteam"], dtype=np.uint8),
            vteam=np.asarray(z["vteam"], dtype=np.uint8),
            frames=np.asarray(z["frames"], dtype=np.int32),
            n_files=int(z["n_files"]),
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
            `(i, j, ok)`，都是 `(size, size)`；`ok = False` 表示这个像素落在 `[0,1]²`
            之外（`[0,1]²` 只覆盖 ±5000 HU，可能比地图的雷达范围小）。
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
    """`MapFrame`（按图名缓存）。地图不在 `MAP_CENTER` / `map.json` 里直接报错。"""
    if name in _FRAMES:
        return _FRAMES[name]
    if name not in MAP_CENTER:
        raise KeyError(f"{name!r} 不在 constants.MAP_CENTER 里（{', '.join(MAP_NAMES)}）")
    info = (table if table is not None else radar_table()).get(name) or {}
    if not info:
        raise KeyError(
            f"{name!r} 没有雷达底图（{RADAR_DIR / 'map.json'} 里没有这一项）。"
            f" 要么补 assets，要么只跑不渲染的 stage。"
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


#: 雷达底图里 alpha 低于这个值就算**背景**（不可走）。源 PNG 是 RGBA，没绘制的地方
#: alpha = 0，但还有两类"不是地"的东西也带 alpha：边缘抗锯齿，以及**地图外的装饰点阵**
#: （de_mirage 背景上有 alpha 20~78 的点）。取 128 一刀切：画实了才算地。
RADAR_BG_ALPHA = 128


def radar_source(frame: MapFrame):
    """雷达底图原图（已缩放到 `frame.size` 的 `PIL.Image`，保留 alpha）。"""
    from PIL import Image

    if not frame.image:
        raise FileNotFoundError(f"{frame.name} 没有底图文件名")
    src = Image.open(RADAR_DIR / frame.image).convert("RGBA")
    if src.size != (frame.size, frame.size):
        src = src.resize((frame.size, frame.size), Image.LANCZOS)
    return src


def radar_rgba(frame: MapFrame) -> np.ndarray:
    """雷达底图 `(size, size, 4)` uint8 RGBA（透明的外围已经压在深色底板上）。

    和 `app/radar.py::_load_staged_radar` 一样：先 alpha-composite 到 `(10, 14, 20)`
    的底板上，再当不透明图用。
    """
    from PIL import Image

    src = radar_source(frame)
    plate = Image.new("RGBA", src.size, (10, 14, 20, 255))
    return np.asarray(Image.alpha_composite(plate, src))


_WALKABLE: dict[tuple[str, int], np.ndarray] = {}


def walkable_from_radar(frame: MapFrame, grid: int = GRID) -> np.ndarray:
    """`(G, G)` bool：**雷达底图上画实了**的格子 = 可走。交付的 `mask` 就是它。

    一个格子只要落进一个 alpha ≥ `RADAR_BG_ALPHA` 的雷达像素就算能走（格子 9.8 HU、
    雷达像素 4~7 HU，所以一个格子平摊到 1~2 个像素）。结果按 `(图名, grid)` 缓存。
    """
    key = (frame.name, int(grid))
    if key in _WALKABLE:
        return _WALKABLE[key]
    alpha = np.asarray(radar_source(frame))[..., 3]
    i, j, ok = frame.radar_cells(grid)
    #: `alpha` 在**画布**坐标上，`i`/`j` 是把画布像素映回格子的表 —— 别把两者混起来：
    #: 这里判的是"这个画布像素画了东西没有"，然后把它落到的格子点亮。
    drawn = (alpha >= RADAR_BG_ALPHA) & ok
    mask = np.zeros((int(grid), int(grid)), dtype=bool)
    mask[j[drawn], i[drawn]] = True
    _WALKABLE[key] = mask
    return mask
