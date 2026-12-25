"""为 128³ 可行走体素预处理静态 ``mesh_block`` 矩阵。

规则（由用户定，2026-12-26）
------------------------------
对每个无序体素对 ``(i, j)``，先从 ``v_i`` 一侧构造 8 个观察点：

* 下面 4 个顶点保持原样；
* 上面 4 个顶点沿 +Z 平移 64 HU，模拟站立时的眼睛高度。

这 8 个观察点分别向 ``v_j`` 的 8 个顶点各发一条射线（64 条）；再从 ``v_j``
一侧按同样的规则向 ``v_i`` 的 8 个顶点发 64 条。任意一条射线没有先撞到地图
mesh，就记 ``mesh_block[i, j] = 0``；只有全部被挡才记 1。
两个方向都测，所以矩阵按构造就是对称的：``mesh_block[i, j] == mesh_block[j, i]``；
对角固定为 0（自己总能看见自己）。

顶点沿用上一版的 1 HU 内缩约定（避免射线端点正好贴在墙/地面上）。射线到
目标的距离留 1 HU 容差（与 ``obstruction.py::_TOL`` 相同）。

输入 / 输出
-----------
输入是 ``maps/walkable_tiles/<map>.npz`` 的 ``tiles`` / ``origin_hu`` /
``cell_size_hu``；顶点用 ``origin_hu + tile * 128`` 计算。体素序号就是
``walkable_tiles`` 里 ``tiles`` 的行号。

输出到 ``maps/mesh_block/<map>.npz``：

    mesh_block      (N, N) bool      True=被 mesh 挡；False=至少一条射线可见
    tiles           (N, 3) int16     与 walkable_tiles 的 tiles 完全一致
    n_pairs, n_blocked_pairs, n_visible_pairs
    n_rays_tested
    map_name, shape, cell_size_hu, origin_hu
    rule                            规则字符串

同时写 ``maps/mesh_block/summary.json``（每图体素数、可见/被挡对数、耗时）。

用法::

    python scripts/build_mesh_block.py --threads 24
    python scripts/build_mesh_block.py --maps de_inferno
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
from numba import njit, prange


REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
from scripts.training_data.view_render import _cast  # noqa: E402

DEFAULT_TILES_DIR = REPO_ROOT / "maps" / "walkable_tiles"
DEFAULT_OUT_DIR = REPO_ROOT / "maps" / "mesh_block"

#: 角点向内缩的距离，和之前 8×8 版本一致。
INSET_HU = 1.0
#: 上面 4 个观察点沿 +Z 抬高的距离。
RAISE_HU = 64.0
#: 射线到端点前多少 HU 仍算通（避免端点贴面的浮点抖动）。
TOL_HU = 1.0

RULE = (
    "128cubes; 8 observer points per source (bottom4 as-is, top4 z+64) "
    "x 8 target vertices, BOTH directions; any unobstructed = mesh_block 0; "
    "diag=0; corners inset 1 HU; hit tolerance 1 HU"
)


@njit(cache=False)
def _clear_line(ox, oy, oz, tx, ty, tz, verts, order, node_min, node_max,
                node_left, node_right, node_start, node_count):
    dx = tx - ox
    dy = ty - oy
    dz = tz - oz
    dist = (dx * dx + dy * dy + dz * dz) ** 0.5
    if dist < 1e-6:
        return True
    dx /= dist
    dy /= dist
    dz /= dist
    hit = _cast(verts, order, node_min, node_max, node_left, node_right,
                node_start, node_count, ox, oy, oz, dx, dy, dz, dist)
    return hit >= dist - TOL_HU


@njit(cache=False, parallel=True)
def block_pairs(observer, corners, ai, bi, verts, order, node_min, node_max,
                node_left, node_right, node_start, node_count):
    """计算一批 i<j 的 ``mesh_block`` 值和实际发射的射线数。"""
    m = ai.size
    blocked = np.zeros(m, dtype=np.uint8)
    rays = np.zeros(m, dtype=np.int32)

    for k in prange(m):
        i = ai[k]
        j = bi[k]
        visible = False

        for s in range(8):
            ox = observer[i, s, 0]
            oy = observer[i, s, 1]
            oz = observer[i, s, 2]
            for t in range(8):
                rays[k] += 1
                if _clear_line(
                    ox, oy, oz, corners[j, t, 0], corners[j, t, 1],
                    corners[j, t, 2], verts, order, node_min, node_max,
                    node_left, node_right, node_start, node_count,
                ):
                    visible = True
                    break
            if visible:
                break

        if not visible:
            for s in range(8):
                ox = observer[j, s, 0]
                oy = observer[j, s, 1]
                oz = observer[j, s, 2]
                for t in range(8):
                    rays[k] += 1
                    if _clear_line(
                        ox, oy, oz, corners[i, t, 0], corners[i, t, 1],
                        corners[i, t, 2], verts, order, node_min, node_max,
                        node_left, node_right, node_start, node_count,
                    ):
                        visible = True
                        break
                if visible:
                    break

        blocked[k] = 0 if visible else 1

    return blocked, rays


def _tile_corners(origin, tiles, cell):
    """128³ 体素的 8 个内缩顶点；上方 4 个再抬高 64 → observer 点。"""
    lo = np.asarray(origin, dtype=np.float64) + tiles.astype(np.float64) * cell
    hi = lo + cell
    corners = np.empty((len(tiles), 8, 3), dtype=np.float64)
    for k in range(8):
        corners[:, k, 0] = np.where((k & 1) != 0, hi[:, 0] - INSET_HU, lo[:, 0] + INSET_HU)
        corners[:, k, 1] = np.where((k & 2) != 0, hi[:, 1] - INSET_HU, lo[:, 1] + INSET_HU)
        corners[:, k, 2] = np.where((k & 4) != 0, hi[:, 2] - INSET_HU, lo[:, 2] + INSET_HU)
    observer = corners.copy()
    observer[:, 4:8, 2] += RAISE_HU  # k bit2=1 是上面 4 个点
    return corners, observer


def _build_one(map_name: str, tiles_dir: Path, out_dir: Path, threads: int,
               view_render):
    t0 = time.perf_counter()
    tp = tiles_dir / f"{map_name}.npz"
    with np.load(tp, allow_pickle=False) as z:
        tiles = np.asarray(z["tiles"]).astype(np.int16, copy=True)
        origin = np.asarray(z["origin_hu"], dtype=np.float64)
        cell = np.asarray(z["cell_size_hu"], dtype=np.float64)
        shape = np.asarray(z["shape"], dtype=np.int32)
    if cell.shape != (3,) or tuple(shape) != (79, 79, 32) or not np.all(cell == 128.0):
        raise ValueError(f"{tp}: 不是 128³ 的 walkable_tiles（shape={shape}, cell={cell}）")

    corners, observer = _tile_corners(origin, tiles, float(cell[0]))
    n = len(tiles)
    ai, bi = np.triu_indices(n, 1)
    ai = ai.astype(np.int32)
    bi = bi.astype(np.int32)

    tmap = time.perf_counter()
    mesh = view_render.load_map(map_name)
    load_map_s = time.perf_counter() - tmap
    tbuild = time.perf_counter()
    blocked, rays = block_pairs(
        observer, corners, ai, bi,
        mesh.verts, mesh.order, mesh.node_min, mesh.node_max,
        mesh.node_left, mesh.node_right, mesh.node_start, mesh.node_count,
    )
    block_s = time.perf_counter() - tbuild

    mat = np.zeros((n, n), dtype=bool)
    mat[ai, bi] = blocked.astype(bool)
    mat[bi, ai] = blocked.astype(bool)
    np.fill_diagonal(mat, False)
    if not np.array_equal(mat, mat.T):
        raise AssertionError("mesh_block 不对称")
    if mat.diagonal().any():
        raise AssertionError("mesh_block 对角不是 0")

    n_pairs = int(ai.size)
    n_blocked = int(blocked.sum())
    info = {
        "map": map_name,
        "n_tiles": int(n),
        "n_pairs": n_pairs,
        "n_blocked_pairs": n_blocked,
        "n_visible_pairs": n_pairs - n_blocked,
        "n_rays_tested": int(rays.astype(np.int64).sum()),
        "load_map_s": round(load_map_s, 2),
        "build_s": round(block_s, 2),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }

    out_path = out_dir / f"{map_name}.npz"
    tmp_path = out_dir / f"{map_name}.tmp.npz"
    np.savez_compressed(
        tmp_path,
        mesh_block=mat,
        tiles=tiles,
        shape=shape,
        cell_size_hu=cell,
        origin_hu=origin,
        map_name=np.asarray(map_name),
        n_pairs=np.asarray(n_pairs, dtype=np.int64),
        n_blocked_pairs=np.asarray(n_blocked, dtype=np.int64),
        n_visible_pairs=np.asarray(n_pairs - n_blocked, dtype=np.int64),
        n_rays_tested=np.asarray(info["n_rays_tested"], dtype=np.int64),
        rule=np.asarray(RULE),
        inset_hu=np.asarray(INSET_HU, dtype=np.float64),
        raise_hu=np.asarray(RAISE_HU, dtype=np.float64),
        tol_hu=np.asarray(TOL_HU, dtype=np.float64),
    )
    tmp_path.replace(out_path)
    info["bytes"] = int(out_path.stat().st_size)

    # 这个缓存很大、且每张图独立：放掉 MapMesh，别让八张图的 BVH 同时留内存。
    view_render.load_map.cache_clear()
    del mesh, corners, observer, blocked, rays, ai, bi, mat
    gc.collect()
    return info


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="构建 128³ walkable 体素的 mesh_block 缓存")
    parser.add_argument("--tiles-dir", type=Path, default=DEFAULT_TILES_DIR)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument(
        "--threads", type=int, default=max(1, min(8, os.cpu_count() or 1)),
        help="numba 线程数（默认 8；实测 32 线程只有约 1.4×，别默认打满）",
    )
    parser.add_argument("--maps", nargs="+", default=None, help="只算指定地图")
    args = parser.parse_args(argv)

    import numba
    from scripts.training_data import view_render

    numba.set_num_threads(max(1, int(args.threads)))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    names = [p.stem for p in sorted(args.tiles_dir.glob("*.npz"))]
    if args.maps is not None:
        names = [n for n in names if n in set(args.maps)]
    if not names:
        raise SystemExit(f"{args.tiles_dir} 里没有可处理的 <map>.npz")

    summary_path = args.out_dir / "summary.json"
    if summary_path.is_file():
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            summary = {}
    else:
        summary = {}
    summary.setdefault("rule", RULE)
    summary.setdefault("threads", int(args.threads))
    summary.setdefault("maps", {})

    outer = time.perf_counter()
    for i, name in enumerate(names, 1):
        print(f"[{i}/{len(names)}] {name} ...", flush=True)
        info = _build_one(name, args.tiles_dir, args.out_dir, args.threads, view_render)
        summary["maps"][name] = info
        summary["threads"] = int(args.threads)
        summary_path.write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"    -> {args.out_dir / (name + '.npz')}  "
            f"N={info['n_tiles']} pairs={info['n_pairs']:,} "
            f"blocked={info['n_blocked_pairs']:,} ({info['n_blocked_pairs']/info['n_pairs']:.1%})  "
            f"build={info['build_s']}s  rays={info['n_rays_tested']:,}",
            flush=True,
        )
    print(f"[done] {len(names)} maps in {time.perf_counter()-outer:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
