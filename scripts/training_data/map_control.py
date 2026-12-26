"""图权控制 ``s(v)`` 的核心计算。

这是 app 可视化和未来训练数据共用的纯计算层，不读写磁盘缓存、不依赖 Flask。
缓存和整场遍历在 ``app/map_control.py``。

口径
----
* 每个回合从空的 ``s(v)`` 开始；只在 4Hz 检查点更新。
* 一个存活玩家 p 在检查点控制 v，当且仅当：
  - p 当前脚底点映射到 v（只要求 alive，不检查视野/闪）；或
  - p 没被致盲，且从 p 的眼睛到 v 的 8 个**原始顶点**里，至少同一个顶点依次通过
    FOV、地图 mesh、烟雾三层判定。
* 8 个顶点不做内缩，射线命中也不留 1 HU 容差。
* ``mesh_block[v, f] == 1`` 时 v 对脚底体素 f 完全被地图挡住，直接跳过精确 BVH；
  它是预筛，最终仍由眼睛到顶点的 BVH 射线判定。f 不在地图体素表里时不做预筛。
* 当前控制者集合 C(v) 的更新规则：
  - C 为空：s(v) 保持不变；
  - C 同时含 CT / T：s(v) = C；
  - C 只有一队，但 s(v) 里有另一队：s(v) = C；
  - 否则（C 与 s 同队或 s 为空）：s(v) = s(v) ∪ C。
* ``s(v)`` 用 uint16 玩家位图表示；第 p 位表示玩家 p。每个 s(v) 永远不会从非空
  变回空。

4Hz 时间轴以回合第一个采样点的 ``round_seconds`` 为起点，每 0.25 秒一个检查点；
取该时刻**或之前最近**的 csz 采样点。存下来的是实际采样帧号，调用方不用假设
csz 一定是 64Hz 或每个 tick 都有采样。
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path
from typing import Callable, Optional

import numpy as np
from numba import njit, prange

from .view_render import FOV_H_DEG, _cast, _dda_dist, load_map, smoke_volumes

__all__ = [
    "CONTROL_HZ",
    "TILES_DIR",
    "MESH_BLOCK_DIR",
    "load_assets",
    "checkpoint_frames",
    "update_state",
    "build_round",
]

#: app 侧按这个频率取检查点。
CONTROL_HZ = 4.0

#: 和 `visualizer/static/js/visibility.js::DEFAULT_ASPECT` 一致（回放页 16:9）。
#: 注意 view_render.ASPECT 是渲染网格的 4:3，不是这里要用的 FOV 宽高比。
FOV_ASPECT = 16.0 / 9.0

_REPO_ROOT = Path(__file__).resolve().parents[2]
TILES_DIR = _REPO_ROOT / "maps" / "walkable_tiles"
MESH_BLOCK_DIR = _REPO_ROOT / "maps" / "mesh_block"


@lru_cache(maxsize=8)
def load_assets(map_name: str) -> dict:
    """加载一张图的静态体素 / 顶点 / mesh_block。

    返回值里的数组只读使用。数组很小（每张图最多 1598 个 tile），但每次
    ``build_round`` 都从磁盘读一遍也毫无意义，所以按地图名缓存在进程里。
    """
    if not map_name or Path(str(map_name)).name != str(map_name):
        raise ValueError(f"非法地图名: {map_name!r}")
    tpath = TILES_DIR / f"{map_name}.npz"
    mpath = MESH_BLOCK_DIR / f"{map_name}.npz"
    if not tpath.is_file():
        raise FileNotFoundError(f"没有可行走体素：{tpath}")
    if not mpath.is_file():
        raise FileNotFoundError(f"没有 mesh_block 缓存：{mpath}")

    with np.load(tpath, allow_pickle=False) as z:
        tiles = np.asarray(z["tiles"]).astype(np.int32, copy=True)
        origin = np.asarray(z["origin_hu"], dtype=np.float64).reshape(3).copy()
        cell = np.asarray(z["cell_size_hu"], dtype=np.float64).reshape(3).copy()
        shape = np.asarray(z["shape"], dtype=np.int64).reshape(3).copy()
    with np.load(mpath, allow_pickle=False) as z:
        mesh_block = np.asarray(z["mesh_block"]).astype(np.bool_, copy=True)

    n = len(tiles)
    if mesh_block.shape != (n, n):
        raise ValueError(f"mesh_block 形状 {mesh_block.shape} 和 N={n} 对不上")
    if not np.all(cell == 128.0):
        raise ValueError(f"{map_name} 不是 128³ 体素: cell={cell.tolist()}")

    lo = origin[None, :] + tiles.astype(np.float64) * cell[None, :]
    corners = np.empty((n, 8, 3), dtype=np.float64)
    for k in range(8):
        corners[:, k, 0] = np.where((k & 1) != 0, lo[:, 0] + cell[0], lo[:, 0])
        corners[:, k, 1] = np.where((k & 2) != 0, lo[:, 1] + cell[1], lo[:, 1])
        corners[:, k, 2] = np.where((k & 4) != 0, lo[:, 2] + cell[2], lo[:, 2])

    # 玩家脚底坐标 → compact tile 号。没有采到的格子是 -1。
    dense = np.full(tuple(int(v) for v in shape), -1, dtype=np.int32)
    dense[tiles[:, 0], tiles[:, 1], tiles[:, 2]] = np.arange(n, dtype=np.int32)

    return {
        "map_name": str(map_name),
        "tiles": tiles,
        "origin": origin,
        "cell": cell,
        "shape": shape,
        "corners": np.ascontiguousarray(corners),
        "mesh_block": np.ascontiguousarray(mesh_block),
        # 按脚底体素连续访问：mesh_by_foot[f, v] == mesh_block[v, f]
        "mesh_by_foot": np.ascontiguousarray(mesh_block.T),
        "dense": dense,
        "n_tiles": n,
    }


def checkpoint_frames(round_seconds, rate_hz: float = CONTROL_HZ) -> np.ndarray:
    """4Hz 检查点对应的 csz 采样帧号（升序、去重）。

    以回合第一个采样的 ``round_seconds`` 为起点，每 ``1/rate_hz`` 秒取一个目标
    时刻，再取该时刻或之前最近的真实采样帧。若 csz 自身的采样率低于 rate_hz，
    某些目标只能落到同一帧上，这里会去重，不会伪造帧。
    """
    secs = np.asarray(round_seconds, dtype=np.float64).reshape(-1)
    if secs.size == 0:
        return np.empty(0, dtype=np.int32)
    if rate_hz <= 0:
        raise ValueError("rate_hz 必须 > 0")
    if np.any(np.diff(secs) < 0):
        raise ValueError("round_seconds 不是递增的")
    t0 = float(secs[0])
    span = max(0.0, float(secs[-1]) - t0)
    n = int(math.floor(span * rate_hz + 1e-9)) + 1
    targets = t0 + np.arange(n, dtype=np.float64) / float(rate_hz)
    idx = np.searchsorted(secs, targets, side="right") - 1
    idx = np.clip(idx, 0, len(secs) - 1).astype(np.int32)
    return np.unique(idx)


def update_state(state: np.ndarray, current: np.ndarray,
                 ct_mask: int, t_mask: int) -> np.ndarray:
    """按 C(v)→s(v) 的规则更新这份 uint16 位图（原地，也返回它）。"""
    current = np.asarray(current, dtype=np.uint16)
    active = current != 0
    if not bool(active.any()):
        return state
    c_ct = (current & np.uint16(ct_mask)) != 0
    c_t = (current & np.uint16(t_mask)) != 0
    old_ct = (state & np.uint16(ct_mask)) != 0
    old_t = (state & np.uint16(t_mask)) != 0
    overwrite = active & ((c_ct & c_t) | (c_ct & old_t) | (c_t & old_ct))
    keep = active & ~overwrite
    state[keep] = state[keep] | current[keep]
    state[overwrite] = current[overwrite]
    return state


@njit(cache=False, parallel=True)
def _visible_masks(
    eyes, fwd, right, up, foot, alive, blinded,
    corners, mesh_block_f, verts, order, node_min, node_max,
    node_left, node_right, node_start, node_count,
    smoke_det, smoke_grids, tan_h, tan_v,
):
    """每个 (玩家, 体素)：是否“同一个顶点”通过 FOV → BVH → 烟雾。

    输入只含当前检查点的数组。返回 (P,N) uint8；脚底命中和 C→s 状态更新
    由 Python 侧完成。
    """
    p_count = eyes.shape[0]
    n_tiles = corners.shape[0]
    out = np.zeros((p_count, n_tiles), np.uint8)
    n_smoke = smoke_det.shape[0]

    for flat in prange(p_count * n_tiles):
        p = flat // n_tiles
        v = flat - p * n_tiles
        if not alive[p] or blinded[p]:
            continue

        f = foot[p]
        if f == v:
            continue                      # 脚底控制，已经由调用方加入 C
        if f >= 0 and mesh_block_f[f, v]:
            continue                      # 粗筛：全部角点射线都被挡

        ox = eyes[p, 0]
        oy = eyes[p, 1]
        oz = eyes[p, 2]
        fx = fwd[p, 0]
        fy = fwd[p, 1]
        fz = fwd[p, 2]
        rx = right[p, 0]
        ry = right[p, 1]
        rz = right[p, 2]
        ux = up[p, 0]
        uy = up[p, 1]
        uz = up[p, 2]

        # 每个顶点必须单独走完整条链：FOV → BVH → 烟雾。
        for c in range(8):
            dx = corners[v, c, 0] - ox
            dy = corners[v, c, 1] - oy
            dz = corners[v, c, 2] - oz
            fd = dx * fx + dy * fy + dz * fz
            if fd <= 0.0:
                continue
            rd = dx * rx + dy * ry + dz * rz
            if rd > fd * tan_h or rd < -fd * tan_h:
                continue
            ud = dx * ux + dy * uy + dz * uz
            if ud > fd * tan_v or ud < -fd * tan_v:
                continue

            dist = math.sqrt(dx * dx + dy * dy + dz * dz)
            if dist < 1e-6:
                out[p, v] = 1
                break
            ndx = dx / dist
            ndy = dy / dist
            ndz = dz / dist

            # 严格口径：必须严格早于目标顶点的 mesh 交点才算挡住。
            hit = _cast(verts, order, node_min, node_max,
                        node_left, node_right, node_start, node_count,
                        ox, oy, oz, ndx, ndy, ndz, dist)
            if hit < dist:
                continue

            blocked = False
            for s in range(n_smoke):
                d = _dda_dist(
                    smoke_grids[s], 12.0,
                    smoke_det[s, 0], smoke_det[s, 1], smoke_det[s, 2],
                    ox, oy, oz, ndx, ndy, ndz, dist,
                )
                if d < dist:
                    blocked = True
                    break
            if blocked:
                continue
            out[p, v] = 1
            break

    return out


def _team_masks(teams) -> tuple[int, int]:
    ct_mask = 0
    t_mask = 0
    for p, team in enumerate(teams):
        if p >= 16:
            raise ValueError("s(v) 位图只支持最多 16 个玩家")
        tag = str(team).upper()
        if tag == "CT":
            ct_mask |= 1 << p
        elif tag == "T":
            t_mask |= 1 << p
    return ct_mask, t_mask


def build_round(rnd: dict, map_name: str, *,
                rate_hz: float = CONTROL_HZ,
                progress: Optional[Callable[[float, str], None]] = None) -> dict:
    """计算一个回合的 4Hz ``s(v)`` 时间线。

    返回的 dict：

    * ``sv``             (K,N) uint16，玩家位图；
    * ``sample_frames``  (K,) int32，对应到 ``rnd["ticks"]`` 下标；
    * ``sample_ticks``   (K,) int64，原始 tick；
    * ``sample_seconds`` (K,) float64，``round_seconds[frame]``；
    * ``tiles``          (N,3) int32；
    * ``n_tiles`` / ``n_frames`` / ``rate_hz`` / ``map_name``。

    不读写 app 的缓存。``progress(frac, msg)`` 是可选的进度回调。
    """
    say = progress or (lambda _frac, _msg: None)
    assets = load_assets(map_name)
    n_tiles = int(assets["n_tiles"])
    tiles = assets["tiles"]
    origin = assets["origin"]
    cell = assets["cell"]
    shape = assets["shape"]
    dense = assets["dense"]
    corners = assets["corners"]
    mesh_by_foot = assets["mesh_by_foot"]

    ticks = np.asarray(rnd.get("ticks") or [], dtype=np.int64)
    secs = np.asarray(rnd.get("round_seconds") or [], dtype=np.float64)
    n_frames = int(ticks.size)
    if n_frames != secs.size:
        raise ValueError(f"ticks({n_frames}) 和 round_seconds({secs.size}) 长度不同")
    frames = checkpoint_frames(secs, rate_hz)
    n_states = int(frames.size)
    if n_states == 0:
        raise ValueError("回合没有采样点")

    players = rnd.get("players") or []
    p_count = len(players)
    if p_count > 16:
        raise ValueError("s(v) 位图只支持最多 16 个玩家")

    # 先只取 4Hz 检查点，避免为全帧都构建临时数组；crouch 用的是 csz 的连续值。
    idx = frames.astype(np.int64)
    x = np.stack([np.asarray(p["x"], dtype=np.float64)[idx] for p in players], axis=1) if players else np.zeros((n_states, 0))
    y = np.stack([np.asarray(p["y"], dtype=np.float64)[idx] for p in players], axis=1) if players else np.zeros((n_states, 0))
    z = np.stack([np.asarray(p["z"], dtype=np.float64)[idx] for p in players], axis=1) if players else np.zeros((n_states, 0))
    yaw = np.stack([np.asarray(p["yaw"], dtype=np.float64)[idx] for p in players], axis=1) if players else np.zeros((n_states, 0))
    pitch = np.stack([np.asarray(p["pitch"], dtype=np.float64)[idx] for p in players], axis=1) if players else np.zeros((n_states, 0))
    crouch = np.stack([np.asarray(p.get("crouch", np.zeros(n_frames)), dtype=np.float64)[idx] for p in players], axis=1) if players else np.zeros((n_states, 0))
    flash = np.stack([np.asarray(p.get("flash", np.zeros(n_frames)), dtype=np.float64)[idx] for p in players], axis=1) if players else np.zeros((n_states, 0))
    alive = np.stack([np.asarray(p.get("alive", np.ones(n_frames)), dtype=np.bool_)[idx] for p in players], axis=1) if players else np.zeros((n_states, 0), dtype=np.bool_)

    # 眼高 / 朝向。和 visibility.js: viewBasis() 的约定一致。
    from demo_extract import recipes

    eye_height = (float(recipes.STANDING_EYE_HEIGHT_HU)
                  - float(recipes.CROUCH_EYE_DROP_HU) * crouch)
    yr = np.deg2rad(yaw)
    pr = np.deg2rad(pitch)
    cy = np.cos(yr)
    sy = np.sin(yr)
    cp = np.cos(pr)
    sp = np.sin(pr)
    fwd = np.stack([cy * cp, sy * cp, -sp], axis=2)
    right = np.stack([sy, -cy, np.zeros_like(sy)], axis=2)
    up = np.stack([cy * sp, sy * sp, cp], axis=2)
    eye_z = z + eye_height
    tan_h = math.tan(math.radians(FOV_H_DEG) * 0.5)
    tan_v = tan_h / FOV_ASPECT

    mesh = load_map(map_name)
    state = np.zeros(n_tiles, dtype=np.uint16)
    sv = np.empty((n_states, n_tiles), dtype=np.uint16)
    ct_mask, t_mask = _team_masks(rnd.get("teams") or [])
    smoke_cache: dict = {}
    say(0.0, "图权：准备几何…")

    for k, fi in enumerate(frames):
        a = alive[k]
        # 脚底体素：floor((脚底 - origin) / 128)。落在表里才算，不 clip。
        xyz = np.stack([x[k], y[k], z[k]], axis=1)
        ijk = np.floor((xyz - origin[None, :]) / cell[None, :]).astype(np.int64)
        inside = np.all((ijk >= 0) & (ijk < shape[None, :]), axis=1)
        foot = np.full(p_count, -1, dtype=np.int32)
        if bool(inside.any()):
            q = ijk[inside]
            foot[inside] = dense[q[:, 0], q[:, 1], q[:, 2]]

        current = np.zeros(n_tiles, dtype=np.uint16)
        for p in range(p_count):
            if a[p] and foot[p] >= 0:
                current[int(foot[p])] |= np.uint16(1 << p)

        smoke_det, smoke_grids = smoke_volumes(rnd, int(ticks[fi]), smoke_cache)
        vis = _visible_masks(
            np.ascontiguousarray(np.stack([x[k], y[k], eye_z[k]], axis=1)),
            np.ascontiguousarray(fwd[k]),
            np.ascontiguousarray(right[k]),
            np.ascontiguousarray(up[k]),
            foot,
            np.ascontiguousarray(a),
            np.ascontiguousarray(flash[k] > 0.0),
            corners, mesh_by_foot,
            mesh.verts, mesh.order, mesh.node_min, mesh.node_max,
            mesh.node_left, mesh.node_right, mesh.node_start, mesh.node_count,
            np.ascontiguousarray(smoke_det), np.ascontiguousarray(smoke_grids),
            tan_h, tan_v,
        )
        for p in range(p_count):
            if a[p] and (flash[k, p] <= 0.0):
                current |= vis[p].astype(np.uint16) << np.uint16(p)
        # bool 数组转 uint16 再左移：numba 返回 uint8，np 左移会推广到 int32，最后截回。

        update_state(state, current, ct_mask, t_mask)
        sv[k] = state
        if k == 0 or k + 1 == n_states or (k + 1) % max(1, n_states // 20) == 0:
            say((k + 1) / n_states, f"图权：{k + 1}/{n_states} 个检查点…")

    return {
        "sv": sv,
        "sample_frames": frames.astype(np.int32),
        "sample_ticks": ticks[frames].astype(np.int64),
        "sample_seconds": secs[frames].astype(np.float64),
        "tiles": tiles.astype(np.int16),
        "origin_hu": origin.astype(np.float64).copy(),
        "cell_size_hu": cell.astype(np.float64).copy(),
        "n_tiles": n_tiles,
        "n_frames": n_frames,
        "rate_hz": float(rate_hz),
        "map_name": str(map_name),
    }
