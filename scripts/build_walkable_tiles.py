"""从 spatial_prediction 的逐帧玩家状态里统计每张地图的可行走体素（128×128×128 HU）。

用法（在仓库根目录；只用 numpy，不需要 torch）::

    python scripts/build_walkable_tiles.py
    python scripts/build_walkable_tiles.py --data F:/BaiduNetdiskDownload/spatial_prediction \
        --out maps/walkable_tiles --workers 16

输入约定
--------
``<data>/train|valid|test/<map>_f<f>_r<r>_n<K>.npz``。每个文件一个回合，K 行 = K 帧。
本脚本只读三个字段：

    ctx_player       (K, 10, 20) float32  列序 = aim.AIM_FEATURES，坐标已归一化到 [0,1]
    ctx_player_mask  (K, 10)     bool     True = 这一帧活着
    map_id           ()          int8     和 constants.MAP_TO_IDX 一致

坐标 / 体素（和训练侧的归一化完全对应）
-------------------------------------
``scripts.training_data.constants`` 的 ``normalize_xyz`` 是::

    x01 = clip(x_world - cx, -5000, 5000) / 5000 * 0.5 + 0.5
    z01 = clip(z_world - cz, -2000, 2000) / 2000 * 0.5 + 0.5

反过来，x01 所在的格子的**世界坐标**下角是 ``(cx - 5000 + ix*128, ...)``，所以::

    ix = floor(x01 * 10000 / 128)  # 0..78
    iy = floor(y01 * 10000 / 128)  # 0..78
    iz = floor(z01 * 4000 / 128)   # 0..31

每张地图的网格相同：shape = (79, 79, 32)，x/y/z 三个方向的体素边长都是 128 HU
（空间体素，不再是薄薄的地板）；原点（下角）存在输出文件的 ``origin_hu``。所有坐标
在归一化的 ±5000 / ±2000 HU 范围之外会被训练侧裁掉，因此直接用 [0,1] 算格号即可
（最后再 clip 兜底）。

「可行走」口径
-------------
**只看 alive（ctx_player_mask == True）**，不再按竖直速度 / on_ground 过滤：
一个活着的玩家这一帧的脚底点 (x,y,z) 落在哪个 128³ 体素，就把那个体素标成可行走。
这包含站立、走路、斜坡，以及跳跃途中 / 空中的点——所以得到的是「alive 玩家脚底
轨迹覆盖到的体素」；跳跃能达到的体素也算可行走。

> 之前试过用 ``|vz| <= 5`` 近似「在地面上」，但起跳最高点的 vz 也接近 0，
> 会把最高点当成地面；而斜坡上站着时 vz 又不为 0。按约定改成只判 alive 后，
> 不再有这两种偏差。

输出
----
``<out>/<map>.npz`` 每张地图一个文件，字段：

    walkable       (79,79,32) bool         walkable[ix,iy,iz]
    tiles          (N,3) int16             True 体素的 (ix,iy,iz)，按 tile_id 排序
    visit_count    (N,) int64              每个体素被 alive 玩家脚底点踩到的帧数
    shape          (3,) int32              (79,79,32)
    cell_size_hu   (3,) float64            (128,128,128)
    origin_hu      (3,) float64            格子 (0,0,0) 下角的世界坐标
    map_name, map_id
    n_files, n_rows, n_alive, n_points      统计（int64）

其中 ``n_points`` 是实际计入的 alive 脚底点（= n_alive − n_nonfinite_xyz，正常数据
两者相等），也等于 ``visit_count.sum()``。

另外写 ``<out>/summary.json``（每图统计 / 耗时），方便不打开 npz 先看一眼。
注意：默认使用 train + valid + test 全部 split（这里只是统计静态地图信息，不训练）。

怎么查询一个**世界坐标**（HU）落在格子里能不能走::

    d = np.load("maps/walkable_tiles/de_mirage.npz")
    idx = np.floor((world_xyz - d["origin_hu"]) / d["cell_size_hu"]).astype(np.int64)
    inside = ((idx >= 0) & (idx < d["shape"])).all(axis=1)
    can_walk = np.zeros(len(idx), dtype=bool)
    can_walk[inside] = d["walkable"][idx[inside, 0], idx[inside, 1], idx[inside, 2]]
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_DATA_ROOT = Path(r"F:\BaiduNetdiskDownload\spatial_prediction")
DEFAULT_OUT_DIR = REPO_ROOT / "maps" / "walkable_tiles"

SPLITS = ("train", "valid", "test")

#: 体素边长（Hammer 单位），x/y/z 都是 128。
TILE_XY = 128
TILE_Z = 128

#: ctx_player 的列（= aim.AIM_FEATURES）：脚底坐标 x, y, z。
COL_X, COL_Y, COL_Z = 0, 1, 2

#: 训练侧 normalize_xyz 的裁剪范围（constants.MAP_RANGE_*）。
#: 这里只写数值是为了让 **worker 进程不要 import scripts.training_data**：
#: 那个包的 __init__ 会 import torch，24 个 spawn worker 一起加载 CUDA DLL 会把
#: Windows 的 pagefile 打满。main 里会用 constants 的值断言这几个数没变。
MAP_RANGE_X = 5000.0
MAP_RANGE_Y = 5000.0
MAP_RANGE_Z = 2000.0

#: 归一化区间对应的物理范围（±5000 / ±2000 HU）→ 网格大小与每单位归一化坐标的格数。
GRID_SHAPE = (
    int(np.ceil(2.0 * MAP_RANGE_X / TILE_XY)),   # 79
    int(np.ceil(2.0 * MAP_RANGE_Y / TILE_XY)),   # 79
    int(np.ceil(2.0 * MAP_RANGE_Z / TILE_Z)),    # 32
)
GRID_SCALE = (
    2.0 * MAP_RANGE_X / TILE_XY,                 # 78.125
    2.0 * MAP_RANGE_Y / TILE_XY,                 # 78.125
    2.0 * MAP_RANGE_Z / TILE_Z,                  # 31.25
)
_SHAPE_NP = np.asarray(GRID_SHAPE, dtype=np.int64)
_SCALE_NP = np.asarray(GRID_SCALE, dtype=np.float64)
_NYZ = GRID_SHAPE[1] * GRID_SHAPE[2]

#: 文件名形如 de_mirage_f0_r3_n97.npz（K 在末尾，是造数 / 读数的契约）。
_FILE_RE = re.compile(r"^(?P<map>.+)_f\d+_r\d+_n(?P<k>\d+)\.npz$")


def tile_keys_from_normalized(xyz01: np.ndarray) -> np.ndarray:
    """(N,3) 的 [0,1] 归一化坐标 → (N,) int32 的扁平 tile id。

    tile id = (ix * ny + iy) * nz + iz。格号最后会 clip 到 [0, shape) 兜底，
    和训练侧 normalize_xyz 的 clip 口径一致。
    """
    idx = np.floor(np.asarray(xyz01, dtype=np.float64) * _SCALE_NP).astype(np.int64)
    np.clip(idx, 0, _SHAPE_NP - 1, out=idx)
    return ((idx[:, 0] * GRID_SHAPE[1] + idx[:, 1]) * GRID_SHAPE[2] + idx[:, 2]).astype(
        np.int32
    )


def decode_tile_keys(keys: np.ndarray) -> np.ndarray:
    """扁平 tile id → (N,3) int16 的 (ix, iy, iz)。"""
    keys = np.asarray(keys, dtype=np.int64)
    ix = keys // _NYZ
    rest = keys % _NYZ
    iy = rest // GRID_SHAPE[2]
    iz = rest % GRID_SHAPE[2]
    return np.stack([ix, iy, iz], axis=1).astype(np.int16)


def _scan_shard(task: tuple[list[str], str, int]) -> tuple:
    """ProcessPool 的一个分片：读若干文件，返回该分片内的 (唯一 tile id, 次数, 统计)。

    不在每个文件上做 Python 级 dict / set 更新（全量有 1.5 亿多个命中点，逐个更新太慢），
    而是把 int32 的 tile id 攒成 list，分片结束时一次性 ``np.unique``。
    """
    files, map_name, expected_map_id = task
    pending: list[np.ndarray] = []
    n_rows = n_alive = n_points = n_nonfinite_xyz = 0

    for path_str in files:
        path = Path(path_str)
        m = _FILE_RE.match(path.name)
        if m is None or m.group("map") != map_name:
            raise ValueError(f"文件名和地图对不上：{path.name}（期望 {map_name}）")

        with np.load(path, allow_pickle=False) as z:
            mask = z["ctx_player_mask"]
            player = z["ctx_player"]
            map_id = int(z["map_id"])

        if map_id != expected_map_id:
            raise ValueError(
                f"{path.name}: map_id={map_id}，期望 {expected_map_id}（{map_name}）"
            )
        if player.ndim != 3 or player.shape[1:] != (10, 20):
            raise ValueError(f"{path.name}: ctx_player 形状是 {player.shape}，期望 (K,10,20)")
        if mask.shape != player.shape[:2]:
            raise ValueError(f"{path.name}: mask 形状 {mask.shape} 和 ctx_player 对不上")
        if int(m.group("k")) != player.shape[0]:
            raise ValueError(
                f"{path.name}: 文件名里的 K={m.group('k')}，数组却有 {player.shape[0]} 行"
            )

        n_rows += int(player.shape[0])
        alive = player[mask]                     # (n, 20) float32
        n_alive += int(alive.shape[0])
        if alive.shape[0] == 0:
            continue

        # 口径：alive 就计入，不按 vz / on_ground 过滤（跳跃途中的点也算）。
        xyz = alive[:, [COL_X, COL_Y, COL_Z]]
        ok = np.isfinite(xyz).all(axis=1)      # 正常数据全有限，只做防御
        n_nonfinite_xyz += int((~ok).sum())
        xyz = xyz[ok]
        n_points += int(xyz.shape[0])
        if xyz.shape[0] == 0:
            continue
        pending.append(tile_keys_from_normalized(xyz))

    if pending:
        keys = np.unique(np.concatenate(pending), return_counts=True)
        return keys[0], keys[1].astype(np.int64), n_rows, n_alive, n_points, n_nonfinite_xyz
    empty = np.empty(0, dtype=np.int32)
    return empty, np.empty(0, dtype=np.int64), n_rows, n_alive, n_points, n_nonfinite_xyz


def _merge_shards(parts: list[tuple]) -> tuple[np.ndarray, np.ndarray, dict]:
    """把各分片 (keys, counts, ...) 合并成整张图的 (keys, counts, 汇总统计)。"""
    all_keys = np.concatenate([p[0] for p in parts]) if parts else np.empty(0, np.int32)
    all_counts = np.concatenate([p[1] for p in parts]) if parts else np.empty(0, np.int64)
    stats = {
        "n_rows": int(sum(p[2] for p in parts)),
        "n_alive": int(sum(p[3] for p in parts)),
        "n_points": int(sum(p[4] for p in parts)),
        "n_nonfinite_xyz": int(sum(p[5] for p in parts)),
    }

    if all_keys.size == 0:
        return np.empty(0, dtype=np.int32), np.empty(0, dtype=np.int64), stats

    order = np.argsort(all_keys, kind="stable")
    keys = all_keys[order].astype(np.int64)
    counts = all_counts[order]
    unique, first = np.unique(keys, return_index=True)
    summed = np.add.reduceat(counts, first)
    return unique.astype(np.int32), summed.astype(np.int64), stats


def _write_map(
    out_path: Path,
    map_name: str,
    map_id: int,
    origin: np.ndarray,
    keys: np.ndarray,
    counts: np.ndarray,
    stats: dict,
    splits: tuple[str, ...],
) -> dict:
    """写一张地图的 npz（dense walkable + sparse tiles / 计数）并返回摘要。"""
    tiles = decode_tile_keys(keys)
    walkable = np.zeros(GRID_SHAPE, dtype=bool)
    walkable[tiles[:, 0], tiles[:, 1], tiles[:, 2]] = True

    common = dict(
        map_name=np.asarray(map_name),
        map_id=np.asarray(map_id, dtype=np.int16),
        splits=np.asarray(",".join(splits)),
        shape=np.asarray(GRID_SHAPE, dtype=np.int32),
        cell_size_hu=np.asarray([TILE_XY, TILE_XY, TILE_Z], dtype=np.float64),
        origin_hu=origin,
    )
    np.savez_compressed(
        out_path,
        walkable=walkable,
        tiles=tiles,
        visit_count=counts,
        **common,
        n_files=np.asarray(stats["n_files"], dtype=np.int64),
        n_rows=np.asarray(stats["n_rows"], dtype=np.int64),
        n_alive=np.asarray(stats["n_alive"], dtype=np.int64),
        n_points=np.asarray(stats["n_points"], dtype=np.int64),
        n_nonfinite_xyz=np.asarray(stats["n_nonfinite_xyz"], dtype=np.int64),
    )
    return {
        **stats,
        "n_tiles": int(tiles.shape[0]),
        "n_files": int(stats["n_files"]),
        "bytes": int(out_path.stat().st_size),
    }


def _file_map_name(path_name: str) -> str:
    m = _FILE_RE.match(path_name)
    if m is None:
        raise ValueError(
            f"名字不是 <map>_f<n>_r<n>_n<K>.npz 的格式：{path_name}"
        )
    return m.group("map")


def main(argv: list[str] | None = None) -> int:
    # 只在主进程 import（并顺带确认写死的 MAP_RANGE_* 还是 constants 里的值）。
    # 模块级不 import：spawn 的 worker 会重新执行本文件顶层，绝不能把 torch 拖进去。
    from scripts.training_data.constants import (
        MAP_CENTER,
        MAP_TO_IDX,
        MAP_RANGE_X as CONST_X,
        MAP_RANGE_Y as CONST_Y,
        MAP_RANGE_Z as CONST_Z,
    )

    if (CONST_X, CONST_Y, CONST_Z) != (MAP_RANGE_X, MAP_RANGE_Y, MAP_RANGE_Z):
        raise RuntimeError(
            "scripts.training_data.constants 的 MAP_RANGE 变了，需要同步本脚本的 "
            f"MAP_RANGE_* 和 GRID_SHAPE（现在 constants={CONST_X, CONST_Y, CONST_Z}）"
        )

    parser = argparse.ArgumentParser(
        description="统计 spatial_prediction 数据里每张地图的可行走体素（128x128x128 HU）"
    )
    parser.add_argument(
        "--data", type=Path, default=DEFAULT_DATA_ROOT,
        help=f"spatial_prediction 根目录（下面有 train/valid/test；默认 {DEFAULT_DATA_ROOT}）",
    )
    parser.add_argument(
        "--out", type=Path, default=DEFAULT_OUT_DIR,
        help=f"输出目录（默认 {DEFAULT_OUT_DIR}）",
    )
    parser.add_argument(
        "--workers", type=int, default=max(1, min(24, os.cpu_count() or 1)),
        help="并行进程数（默认 min(24, CPU 核数)）",
    )
    parser.add_argument(
        "--splits", nargs="+", choices=SPLITS, default=list(SPLITS),
        help="用哪些 split（默认 train valid test 全用）",
    )
    parser.add_argument(
        "--maps", nargs="+", choices=sorted(MAP_CENTER), default=None,
        help="只处理这些地图（默认数据里出现的全部地图）",
    )
    parser.add_argument(
        "--max-files-per-map", type=int, default=None,
        help="调试用：每张图最多读 N 个文件（输出仍写到 --out，别当成全量结果）",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    data = args.data
    out_dir: Path = args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    splits = tuple(dict.fromkeys(args.splits))
    workers = max(1, int(args.workers))

    # ── 发现文件，按地图分组 ───────────────────────────────────────────────
    by_map: dict[str, list[Path]] = {name: [] for name in MAP_CENTER}
    for split in splits:
        split_dir = data / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"找不到 split 目录：{split_dir}")
        n_before = sum(len(v) for v in by_map.values())
        for p in split_dir.iterdir():
            if p.suffix != ".npz" or not p.is_file():
                continue
            name = _file_map_name(p.name)
            if name not in by_map:
                raise ValueError(
                    f"{p.name}: 地图 {name!r} 不在 constants.MAP_CENTER 里"
                )
            by_map[name].append(p)
        print(f"[scan] {split}: +{sum(len(v) for v in by_map.values()) - n_before} 个 npz")

    maps = sorted(by_map) if args.maps is None else list(args.maps)
    maps = [m for m in maps if by_map[m]]
    for m in maps:
        by_map[m].sort(key=lambda p: p.name)
        if args.max_files_per_map is not None:
            by_map[m] = by_map[m][: args.max_files_per_map]
    print(
        f"[scan] {len(maps)} 张图 / {sum(len(v) for v in by_map.values()):,} 个文件；"
        f"口径=alive；workers={workers}"
    )

    summary: dict = {
        "data_root": str(data),
        "splits": list(splits),
        "tile_xy_hu": TILE_XY,
        "tile_z_hu": TILE_Z,
        "grid_shape": list(GRID_SHAPE),
        "rule": "alive (ctx_player_mask); no vz/on_ground filter; includes jumping",
        "maps": {},
    }

    executor = ProcessPoolExecutor(max_workers=workers)
    try:
        for mi, name in enumerate(maps, 1):
            files = by_map[name]
            map_id = MAP_TO_IDX[name]
            n_chunks = min(len(files), workers * 4)
            size = (len(files) + n_chunks - 1) // n_chunks
            chunks = [
                [str(p) for p in files[i : i + size]]
                for i in range(0, len(files), size)
            ]

            print(
                f"\n[{mi}/{len(maps)}] {name}: {len(files):,} 个文件，"
                f"{n_chunks} 个分片..."
            )
            t0 = time.perf_counter()
            parts = []
            done = 0
            futures = [
                executor.submit(_scan_shard, (chunk, name, map_id))
                for chunk in chunks
            ]
            for fut in as_completed(futures):
                part = fut.result()       # 让子进程里的异常直接冒出来
                parts.append(part)
                done += 1
                if done == len(futures) or done % max(1, len(futures) // 8) == 0:
                    print(
                        f"    分片 {done}/{len(futures)}  {time.perf_counter() - t0:.0f}s",
                        flush=True,
                    )

            keys, counts, stats = _merge_shards(parts)
            stats["n_files"] = len(files)
            cx, cy, cz = MAP_CENTER[name]
            origin = np.asarray(
                [cx - MAP_RANGE_X, cy - MAP_RANGE_Y, cz - MAP_RANGE_Z],
                dtype=np.float64,
            )
            info = _write_map(
                out_dir / f"{name}.npz", name, map_id, origin, keys, counts,
                stats, splits,
            )
            summary["maps"][name] = info
            print(
                f"    → {out_dir / f'{name}.npz'}  tiles={info['n_tiles']:,}  "
                f"alive={info['n_alive']:,}  "
                f"size={info['bytes'] / 1e6:.2f} MB  "
                f"({time.perf_counter() - t0:.1f}s)"
            )
    finally:
        executor.shutdown(wait=True, cancel_futures=True)

    summary["elapsed_s"] = round(time.perf_counter() - t_start, 2)
    summary_path = out_dir / "summary.json"
    summary_path.write_text(
        json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"\n[done] {len(summary['maps'])} 张图，{summary['elapsed_s']}s；"
        f"摘要 {summary_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
