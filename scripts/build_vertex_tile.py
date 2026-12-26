#!/usr/bin/env python3
"""预处理地图网格的顶点归属：``<map>.vertex_tile.npz``。

“图权 → 顶点染色”模式需要知道每个顶点属于哪个可行走体素。这张表和回合无关，
所以每个 OBJ 只建一次，缓存在 OBJ 旁边。之后浏览器打开地图直接读 NPZ 的解压
数据，不再解析 OBJ。

用法::

    python scripts/build_vertex_tile.py             # 建缺失的（已有的跳过）
    python scripts/build_vertex_tile.py --force     # 全部重建
    python scripts/build_vertex_tile.py --map de_inferno
    python scripts/build_vertex_tile.py --maps-dir D:\\maps\\optimized_obj_files
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from app import map_vertex_cache as cache  # noqa: E402

DEFAULT_MAPS_DIR = _REPO_ROOT / "maps" / "optimized_obj_files"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="预处理地图顶点的可行走体素归属，写入 .vertex_tile.npz")
    ap.add_argument("--map", action="append", metavar="NAME", help="只处理这张图（可重复）")
    ap.add_argument("--maps-dir", default=str(DEFAULT_MAPS_DIR), help="OBJ 所在目录")
    ap.add_argument("--tiles-dir", default=None, help="walkable_tiles 所在目录（默认随仓库）")
    ap.add_argument("--force", action="store_true", help="忽略已有缓存，全部重建")
    args = ap.parse_args(argv)

    maps_dir = Path(args.maps_dir)
    if args.map:
        objs = [maps_dir / f"{name}.obj" for name in args.map]
    else:
        objs = sorted(maps_dir.glob("*.obj"))
    if not objs:
        print(f"没有 .obj：{maps_dir}", file=sys.stderr)
        return 2

    failed = 0
    t_all = time.perf_counter()
    for i, obj in enumerate(objs, 1):
        name = obj.stem
        try:
            if not obj.is_file():
                raise cache.VertexTileCacheError(f"文件不存在：{obj}")
            got = cache.ensure_map_vertex_cache(
                obj,
                tiles_path=(Path(args.tiles_dir) / f"{name}.npz") if args.tiles_dir else None,
                force=args.force,
            )
            print(
                f"[{i}/{len(objs)}] {name}: {got['source']} "
                f"{got['n_vertices']} 顶点 / {got['n_hits']} 命中 / "
                f"{got['ms']} ms -> {cache.cache_path(obj).name}",
                flush=True,
            )
        except Exception as exc:  # noqa: BLE001 - 一张图失败不挡其余图
            failed += 1
            print(f"[{i}/{len(objs)}] {name}: ERROR {type(exc).__name__}: {exc}", flush=True)
    print(f"done in {time.perf_counter() - t_all:.1f}s, {len(objs) - failed}/{len(objs)} ok")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
