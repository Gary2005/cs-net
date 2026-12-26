#!/usr/bin/env python3
"""顶点染色前置缓存（<map>.vertex_tile.npz）的规则测试。

不跑真实地图（那要解析 136 MB 的 OBJ）：用几颗手工顶点测最容易错的边界和顺序 ——
半开区间归属、OBJLoader 的扇形三角化顺序、Uint16 哨兵和 basis 失效。
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np

_ROOT = Path(__file__).resolve().parent.parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

try:
    sys.stdout.reconfigure(encoding="utf-8")
except (AttributeError, OSError):
    pass


def _check(name: str, cond: bool, detail: str = "") -> None:
    if not cond:
        raise AssertionError(f"{name}: {detail}")
    print(f"  ✓ {name}")


def _tile(gx: float, gy: float, gz: float) -> tuple[float, float, float]:
    """game 空间（HU）→ three 空间（米，y-up 换轴）的 OBJ 顶点。"""
    s = 0.0254
    return (gy * s, gz * s, gx * s)


def test_vertex_ids_and_boundary() -> None:
    from app import map_vertex_cache as mv

    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        tiles = Path(td) / "tiny_tiles.npz"
        tiles_arg = np.array([[0, 0, 0], [1, 0, 0], [0, 0, 1]], dtype=np.int16)
        np.savez(
            tiles,
            tiles=tiles_arg,
            origin_hu=np.array([0.0, 0.0, 0.0]),
            cell_size_hu=np.array([128.0, 128.0, 128.0]),
            shape=np.array([4, 3, 2], dtype=np.int32),
        )

        # 顶点 1 在 tile(0,0,0)；2 名义上是 x=128 的边界（经过 OBJ 的 float32
        # 往返后略小于 128，floor 归 0）；3 在 x 的正方向；4 在 z 的正方向；
        # 5 在 shape 外；6 在没被采样的格（1,0,1）里 → 只能算“无归属”。
        vs = [
            _tile(64, 64, 64), _tile(128, 64, 64), _tile(200, 64, 64),
            _tile(64, 64, 200), _tile(-10, 0, 0), _tile(200, 0, 200),
        ]
        obj = td / "tiny.obj"
        lines = ["# test\n"] + [
            "v " + " ".join(f"{x:.9f}" for x in p) + "\n" for p in vs
        ] + [
            "f 1 2 3\n",
            "f 1 2 3 4\n",          # 四边形按 (1,2,3), (1,3,4) 展开
            "f 5/1 6/2 4/3\n",       # 带斜杠的索引也只看第一段
        ]
        obj.write_text("".join(lines), encoding="utf-8")

        got = mv.build_map_vertex_cache(obj, tiles_path=tiles)
        ids = got["vertex_tile_id"]
        want = np.array(
            [0, 0, 1, 0, 0, 1, 0, 1, 2, 65535, 65535, 2], dtype=np.uint16
        )
        _check("12 个展开顶点 = 1 + 2 + 1 个三角形", ids.tolist() == want.tolist(), str(ids))
        _check("不在可行走体素内 / 在未采样格 → 65535", ids.tolist()[-3:] == [65535, 65535, 2])
        _check("计数与 Uint16 小端字节", int(got["n_triangles"]) == 4
               and int(got["n_hits"]) == 10 and ids.dtype == np.uint16)

        # 边界归属：用同一条 floor 规则，差一个 float32 ulp 就会去相邻格；每个
        # 顶点只得到一个编号，永远不会同时命中两格。
        edge = np.float32(128.0 * 0.0254)
        hi = np.nextafter(edge, np.float32(np.inf))
        lo = np.nextafter(edge, np.float32(-np.inf))
        near = np.array([[0.0, 0.0, hi], [0.0, 0.0, lo]], dtype=np.float32)
        near_ids = mv._tile_ids_for_vertices(near, {
            "tiles": tiles_arg, "origin": np.zeros(3), "cell": np.full(3, 128.0),
            "shape": np.array([4, 3, 2]),
        })
        _check("边界上/下的顶点沿 floor 各只归一侧（1 和 0）",
               near_ids.tolist() == [1, 0], str(near_ids))
        path = mv.cache_path(obj)
        _check("写的是 OBJ 旁边的 <map>.vertex_tile.npz", path.is_file())

        again = mv.load_map_vertex_cache(obj, tiles_path=tiles)
        _check("第二次直接命中 NPZ，数组相同",
               again is not None and np.array_equal(again["vertex_tile_id"], ids))
        hit = mv.ensure_map_vertex_cache(obj, tiles_path=tiles)
        _check("ensure 报告 cache", hit["source"] == "cache" and hit["n_vertices"] == 12)

        # 改 OBJ 的尾部（判 basis 的头尾 + size）→ 旧缓存必须失效。
        with obj.open("a", encoding="utf-8") as fh:
            fh.write("\n# changed\n")
        _check("OBJ 变了 → basis 失效", mv.load_map_vertex_cache(obj, tiles_path=tiles) is None)
        _check("force/rebuild 后又能读", mv.ensure_map_vertex_cache(obj, tiles_path=tiles)["source"] == "built")


def main() -> int:
    for fn in (test_vertex_ids_and_boundary,):
        print(f"\n[{fn.__name__}]")
        fn()
    print("\nmap vertex-tile cache tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
