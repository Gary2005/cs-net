"""地图 OBJ 顶点的体素归属缓存 ``<map>.vertex_tile.npz``。

“顶点染色”图权模式需要在 GPU 顶点着色器里知道每个顶点属于哪个可行走体素。
这一步只跟地图几何和可行走体素有关，和回合 / 时间无关，所以每个地图只算一次：

    vertex_tile_id[i] = s(v) 里的体素下标，65535 = 不在任何可行走体素内

数组按浏览器 ``OBJLoader`` 展开后的非索引顶点顺序存——也就是三角形顺序 × 3。
文件放在 OBJ 旁边，每次打开地图直接读；地图或体素表变了，``basis`` 对不上，
会自动重建。

边界约定和 :mod:`scripts.training_data.map_control` 的体素网格一致：用半开区间
``floor((coord - origin) / cell)`` 找格子，坐标正好落在边界上时归“正方向”那一格。
因此一个顶点永远只会得到一个体素编号，不会同时属于两个体素。
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from pathlib import Path
from typing import Optional

import numpy as np

#: 缓存格式 / 归属规则版本。改边界约定或 OBJ 顶点顺序就 +1。
CACHE_VERSION = 1

CACHE_SUFFIX = ".vertex_tile.npz"
SENTINEL = 0xFFFF

#: ``scene.js::SCALE``：three 空间的米 → game 空间的 HU。
SCALE = 0.0254

_ROOT = Path(__file__).resolve().parents[1]
_TILES_DIR = _ROOT / "maps" / "walkable_tiles"

#: 两个线程同时打开同一张图（例如地图刚加载完 + 用户马上去点顶点染色）时，
#: 只让一个线程做重活。
_BUILD_LOCK = threading.Lock()


class VertexTileCacheError(RuntimeError):
    """缓存读不了 / 画出来的几何对不上。消息可以直接给用户看。"""


def cache_path(obj_path: str | Path) -> Path:
    """缓存和 OBJ 放一起：``de_inferno.obj`` → ``de_inferno.vertex_tile.npz``。"""
    return Path(obj_path).with_suffix(CACHE_SUFFIX)


def _tiles_path(map_name: str, tiles_dir: Optional[str | Path] = None) -> Path:
    if tiles_dir is not None:
        return Path(tiles_dir) / f"{map_name}.npz"
    # 开发态 = 仓库根；冻结态 = ``_internal``（packaging spec 把这两份小表随包）。
    candidates = [_TILES_DIR]
    try:
        from .paths import resources_dir

        candidates.insert(0, resources_dir() / "maps" / "walkable_tiles")
    except Exception:  # noqa: BLE001 - 独立跑脚本时没有 app 包也不致命
        pass
    for base in candidates:
        hit = base / f"{map_name}.npz"
        if hit.is_file():
            return hit
    return candidates[0] / f"{map_name}.npz"


def _read_tiles(tiles_path: Path) -> dict:
    try:
        with np.load(tiles_path, allow_pickle=False) as z:
            tiles = np.asarray(z["tiles"], dtype=np.int32)
            origin = np.asarray(z["origin_hu"], dtype=np.float64).reshape(3).copy()
            cell = np.asarray(z["cell_size_hu"], dtype=np.float64).reshape(3).copy()
            shape = np.asarray(z["shape"], dtype=np.int64).reshape(3).copy()
    except (OSError, KeyError, ValueError) as exc:
        raise VertexTileCacheError(f"读不了可行走体素表：{tiles_path}（{exc}）") from exc
    if tiles.ndim != 2 or tiles.shape[1] != 3 or len(tiles) == 0:
        raise VertexTileCacheError(f"可行走体素表格式不对：{tiles_path}")
    if len(tiles) >= SENTINEL:
        raise VertexTileCacheError(f"体素数 {len(tiles)} 太多，uint16 放不下")
    if not np.all(cell == 128.0):
        raise VertexTileCacheError(f"这张图的体素尺寸不是 128³：{cell.tolist()}")
    return {"tiles": np.ascontiguousarray(tiles), "origin": origin, "cell": cell, "shape": shape}


def _obj_signature(path: Path) -> str:
    """文件大小 + 头和尾各 64 KiB 的哈希。

    比 mtime 稳：打包时复制文件会改 mtime，但缓存不该因此失效；同时比
    “只看大小” 更可能发现 OBJ 被换掉。
    """
    st = path.stat()
    size = int(st.st_size)
    h = hashlib.sha1()
    with path.open("rb") as fh:
        h.update(fh.read(65536))
        if size > 65536:
            fh.seek(max(0, size - 65536))
            h.update(fh.read(65536))
    return f"{size}:{h.hexdigest()}"


def _basis(map_name: str, obj_path: Path, tile_data: dict) -> str:
    h = hashlib.sha1()
    parts = [
        f"vertex-tile-v{CACHE_VERSION}",
        f"map={map_name}",
        f"obj={_obj_signature(obj_path)}",
        f"shape={tile_data['shape'].tolist()}",
    ]
    h.update("|".join(parts).encode("utf-8"))
    h.update(np.ascontiguousarray(tile_data["tiles"]).tobytes())
    h.update(tile_data["origin"].astype("<f8").tobytes())
    h.update(tile_data["cell"].astype("<f8").tobytes())
    return h.hexdigest()[:20]


def _parse_obj_index(token: bytes, n_vertices: int) -> int:
    """``a`` / ``a/b`` / ``a/b/c`` → 0 基顶点下标。支持负的 OBJ 相对下标。"""
    first = token.split(b"/", 1)[0]
    if not first:
        raise VertexTileCacheError(f"OBJ 面里有空顶点下标：{token!r}")
    try:
        raw = int(first)
    except ValueError as exc:
        raise VertexTileCacheError(f"OBJ 面里的顶点下标不是整数：{token!r}") from exc
    idx = raw - 1 if raw > 0 else n_vertices + raw
    if idx < 0 or idx >= n_vertices:
        raise VertexTileCacheError(f"OBJ 顶点下标越界：{raw}（共 {n_vertices} 个顶点）")
    return idx


def _read_obj_geometry(path: Path) -> tuple[np.ndarray, np.ndarray, int]:
    """读出浏览器看到的顶点位置（float32）和展开后的面索引（三角形 × 3）。

    返回 ``(vertices float32 (V,3), face_indices int32 flat, triangle_count)``。
    面按 OBJLoader 的扇形三角化顺序展开：``(v0, v1, v2), (v0, v2, v3), ...``。
    不能像颜色侧车那样只数面数——数组必须和浏览器里 ``geometry.position``
    一项一项同位置，否则顶点会染错。
    """
    v_buf = bytearray()
    f_buf = bytearray()
    n_vertices = 0
    tri_count = 0

    try:
        fh = path.open("rb")
    except OSError as exc:
        raise VertexTileCacheError(f"读不了地图 OBJ：{path}（{exc}）") from exc
    with fh:
        for line in fh:
            if line.startswith(b"v "):
                v_buf.extend(line[2:])
                n_vertices += 1
            elif line.startswith(b"f "):
                parts = line.split()[1:]
                if len(parts) < 3:
                    continue
                # 快速路：官方 OBJ 99.9% 是普通三角形 "f a b c"。
                simple = len(parts) == 3 and b"/" not in line and b"-" not in line
                if simple:
                    f_buf.extend(parts[0] + b" " + parts[1] + b" " + parts[2] + b" ")
                    tri_count += 1
                    continue
                # 慢路：n-gon → 扇形三角化；有斜杠 / 负下标时也只留第一段。
                idx = [_parse_obj_index(p, n_vertices) for p in parts]
                for j in range(1, len(idx) - 1):
                    f_buf.extend(f"{idx[0] + 1} {idx[j] + 1} {idx[j + 1] + 1} ".encode())
                    tri_count += 1

    if n_vertices == 0 or tri_count == 0:
        raise VertexTileCacheError(f"OBJ 里没有可用的顶点或面：{path}")

    v_tokens = bytes(v_buf).split()
    if len(v_tokens) != n_vertices * 3:
        raise VertexTileCacheError(
            f"OBJ 的 v 行不是 3 个数（{n_vertices} 行，{len(v_tokens)} 个数）：{path}"
        )
    # OBJLoader 是 parseFloat（double）→ 写进 Float32Array。先 double 再 cast，
    # 和浏览器逐位一致。
    verts64 = np.array(v_tokens, dtype=np.float64)
    del v_tokens
    verts = verts64.reshape(-1, 3).astype(np.float32)
    del verts64

    f_tokens = bytes(f_buf).split()
    if len(f_tokens) != tri_count * 3:
        raise VertexTileCacheError(f"OBJ 的面索引解析不完整（{len(f_tokens)} 个数）：{path}")
    idx = np.array(f_tokens, dtype=np.int32)
    del f_tokens
    idx -= 1
    if int(idx.min(initial=0)) < 0 or int(idx.max(initial=-1)) >= n_vertices:
        raise VertexTileCacheError(f"OBJ 的面索引越界：{path}")
    return np.ascontiguousarray(verts), np.ascontiguousarray(idx), tri_count


def _tile_ids_for_vertices(verts: np.ndarray, tile_data: dict) -> np.ndarray:
    """每个 OBJ 顶点（V 个）属于哪个可行走体素；-1 = 不在任何体素内。"""
    tiles = tile_data["tiles"]
    origin = tile_data["origin"]
    cell = tile_data["cell"]
    shape = tuple(int(v) for v in tile_data["shape"])
    n = len(verts)

    # three (x,y,z) → game (z,x,y) / SCALE；这一步要和 JS 端的 /SCALE 完全同序。
    gx = verts[:, 2].astype(np.float64) / SCALE
    gy = verts[:, 0].astype(np.float64) / SCALE
    gz = verts[:, 1].astype(np.float64) / SCALE
    tx = np.floor((gx - float(origin[0])) / float(cell[0])).astype(np.int64)
    ty = np.floor((gy - float(origin[1])) / float(cell[1])).astype(np.int64)
    tz = np.floor((gz - float(origin[2])) / float(cell[2])).astype(np.int64)

    dense = np.full(shape, -1, dtype=np.int32)
    dense[tiles[:, 0], tiles[:, 1], tiles[:, 2]] = np.arange(len(tiles), dtype=np.int32)
    inside = (
        (tx >= 0) & (tx < shape[0])
        & (ty >= 0) & (ty < shape[1])
        & (tz >= 0) & (tz < shape[2])
    )
    out = np.full(n, -1, dtype=np.int32)
    out[inside] = dense[tx[inside], ty[inside], tz[inside]]
    return out


def build_map_vertex_cache(
    obj_path: str | Path,
    *,
    tiles_path: Optional[str | Path] = None,
    map_name: Optional[str] = None,
) -> dict:
    """解析 OBJ + 可行走体素，生成缓存内容，并原子写到 ``<map>.vertex_tile.npz``。"""
    obj_path = Path(obj_path)
    map_name = str(map_name or obj_path.stem)
    tp = Path(tiles_path) if tiles_path is not None else _tiles_path(map_name)
    tile_data = _read_tiles(tp)
    t0 = time.perf_counter()
    verts, face_idx, tri_count = _read_obj_geometry(obj_path)
    vertex_tile = _tile_ids_for_vertices(verts, tile_data)
    ids = vertex_tile[face_idx]
    ids = np.where(ids >= 0, ids, SENTINEL).astype(np.uint16)
    basis = _basis(map_name, obj_path, tile_data)

    result = {
        "vertex_tile_id": np.ascontiguousarray(ids),
        "n_vertices": np.asarray(int(ids.size), dtype=np.int64),
        "n_triangles": np.asarray(int(tri_count), dtype=np.int64),
        "n_tiles": np.asarray(int(len(tile_data["tiles"])), dtype=np.int32),
        "n_hits": np.asarray(int(np.count_nonzero(ids != SENTINEL)), dtype=np.int64),
        "map_name": np.asarray(map_name),
        "basis": np.asarray(basis),
        "tiles": np.ascontiguousarray(tile_data["tiles"], dtype=np.int16),
        "origin_hu": np.asarray(tile_data["origin"], dtype=np.float64),
        "cell_size_hu": np.asarray(tile_data["cell"], dtype=np.float64),
    }

    path = cache_path(obj_path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "wb") as fh:
            np.savez_compressed(fh, **result)
        os.replace(tmp, path)
        written = True
    except OSError as exc:  # 只读安装目录也照样把数组返回给本次请求
        print(f"[map-vertex] 写缓存失败 {path.name}: {type(exc).__name__}: {exc}", flush=True)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        written = False

    result["written"] = written
    result["ms"] = int(round((time.perf_counter() - t0) * 1000))
    return result


def load_map_vertex_cache(
    obj_path: str | Path,
    *,
    tiles_path: Optional[str | Path] = None,
    map_name: Optional[str] = None,
) -> Optional[dict]:
    """读已经建好的 NPZ；没有 / 坏了 / basis 过期时返回 ``None``。"""
    obj_path = Path(obj_path)
    map_name = str(map_name or obj_path.stem)
    path = cache_path(obj_path)
    if not path.is_file():
        return None
    try:
        tile_path = Path(tiles_path) if tiles_path is not None else _tiles_path(map_name)
        tile_data = _read_tiles(tile_path)
        want = _basis(map_name, obj_path, tile_data)
        with np.load(path, allow_pickle=False) as z:
            got = str(z["basis"].item())
            ids = np.asarray(z["vertex_tile_id"])
            n_tiles = int(z["n_tiles"])
            n_vertices = int(z["n_vertices"])
            if (
                got != want
                or int(z["n_triangles"]) * 3 != ids.size
                or ids.dtype != np.uint16
                or ids.ndim != 1
                or n_vertices != ids.size
                or n_tiles != len(tile_data["tiles"])
                or str(z["map_name"].item()) != map_name
            ):
                return None
            ids = ids.copy()
    except (OSError, KeyError, ValueError, VertexTileCacheError):
        return None
    return {"vertex_tile_id": ids, "n_tiles": n_tiles, "n_vertices": n_vertices,
            "n_hits": int(np.count_nonzero(ids != SENTINEL)), "basis": want,
            "written": False, "ms": 0}


def ensure_map_vertex_cache(
    obj_path: str | Path,
    *,
    tiles_path: Optional[str | Path] = None,
    map_name: Optional[str] = None,
    force: bool = False,
) -> dict:
    """命中就读 NPZ；没有就只建一次并写盘。``source`` = cache / built。"""
    with _BUILD_LOCK:
        if not force:
            got = load_map_vertex_cache(obj_path, tiles_path=tiles_path, map_name=map_name)
            if got is not None:
                got["source"] = "cache"
                return got
        made = build_map_vertex_cache(obj_path, tiles_path=tiles_path, map_name=map_name)
        made["source"] = "built"
        return made


def vertex_tile_bytes(obj_path: str | Path, **kwargs) -> tuple[bytes, dict]:
    """给 HTTP 路由用：NPZ 解回 uint16 小端字节 + 计数元数据。"""
    got = ensure_map_vertex_cache(obj_path, **kwargs)
    ids = np.ascontiguousarray(got["vertex_tile_id"], dtype="<u2")
    return ids.tobytes(), {
        "n_vertices": int(got["n_vertices"]),
        "n_tiles": int(got["n_tiles"]),
        "n_hits": int(got["n_hits"]),
        "source": got["source"],
        "ms": got["ms"],
        "basis": got["basis"],
    }
