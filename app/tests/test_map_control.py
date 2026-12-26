#!/usr/bin/env python3
"""图权 s(v) 的共享计算层 + app 缓存的轻量单元测试。

不跑整回合的真实几何（那个需要地图 BVH，单独做端到端验证）：这里测容易
写错的纯规则 —— C→s 的四条分支、4Hz 时间轴、原顶点几何和缓存失效判定。
"""

from __future__ import annotations

import tempfile
import sys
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


def test_state_machine() -> None:
    from scripts.training_data import map_control

    ct = 0b0011      # 0,1 = CT
    t = 0b1100       # 2,3 = T
    s = np.zeros(5, dtype=np.uint16)
    map_control.update_state(s, np.array([1, 8, 0, 0, 0], np.uint16), ct, t)
    _check("空 → 先写入当前控制者", s.tolist() == [1, 8, 0, 0, 0], str(s))
    map_control.update_state(s, np.array([2, 0, 0, 0, 0], np.uint16), ct, t)
    _check("同队继续累加", s.tolist() == [3, 8, 0, 0, 0], str(s))
    map_control.update_state(s, np.array([0, 12, 0, 0, 0], np.uint16), ct, t)
    _check("C 同时含两队 → 覆盖为 C", s.tolist() == [3, 12, 0, 0, 0], str(s))
    map_control.update_state(s, np.array([4, 0, 0, 0, 0], np.uint16), ct, t)
    _check("C 同队但 s 有另一队 → 覆盖为 C", s.tolist() == [4, 12, 0, 0, 0], str(s))
    before = s.copy()
    map_control.update_state(s, np.zeros(5, np.uint16), ct, t)
    _check("C 为空 → s 保持不变", np.array_equal(s, before), str(s))
    _check("s 一旦非空不会变空", s.tolist() == [4, 12, 0, 0, 0])


def test_checkpoint_frames() -> None:
    from scripts.training_data.map_control import checkpoint_frames

    secs = np.arange(0, 257) / 64.0
    idx = checkpoint_frames(secs, 4.0)
    _check("64Hz 4 秒 → 17 个 4Hz 检查点", idx.tolist() == list(range(0, 257, 16)), str(idx))

    coarse = np.array([0.0, 0.125, 0.25, 0.375, 0.5])
    _check("8Hz 输入 → 4Hz 的帧号", checkpoint_frames(coarse, 4).tolist() == [0, 2, 4])
    low = np.array([0.0, 0.5, 1.0])
    _check("低于 4Hz 的输入 → 去重不伪造", checkpoint_frames(low, 4).tolist() == [0, 1, 2])
    _check("空输入", checkpoint_frames([], 4).size == 0)


def test_geometry_inputs() -> None:
    from scripts.training_data import map_control

    a = map_control.load_assets("de_inferno")
    n = a["n_tiles"]
    _check("de_inferno 128³ tile 数", n == 1189, str(n))
    lo = a["origin"][None, :] + a["tiles"].astype(np.float64) * a["cell"][None, :]
    _check("8 个顶点是原始立方体的角（无内缩）",
           np.allclose(a["corners"].min(axis=1), lo)
           and np.allclose(a["corners"].max(axis=1), lo + a["cell"][None, :]))
    _check("mesh_block 对称且 diag 为 0",
           np.array_equal(a["mesh_block"], a["mesh_block"].T)
           and not a["mesh_block"].diagonal().any())


def test_cache_roundtrip() -> None:
    from app import map_control

    with tempfile.TemporaryDirectory() as td:
        csz = Path(td) / "a.csz"
        csz.write_bytes(b"x")
        res = {
            "sv": np.array([[1, 8, 3]], dtype=np.uint16),
            "sample_frames": np.array([0], dtype=np.int32),
            "sample_ticks": np.array([100], dtype=np.int64),
            "sample_seconds": np.array([0.0], dtype=np.float64),
            "tiles": np.array([[0, 0, 0], [1, 0, 0], [2, 0, 0]], dtype=np.int16),
            "origin_hu": np.array([0.0, 0.0, 0.0]),
            "cell_size_hu": np.array([128.0, 128.0, 128.0]),
            "rate_hz": 4.0,
            "n_frames": 10,
        }
        b = map_control.basis("de_inferno")
        path = map_control._save(csz, 0, "de_inferno", res, b)
        _check("缓存文件写出", path is not None and path.is_file())
        _check("has 命中", map_control.has(csz, 0, 10, map_name="de_inferno"))
        _check("n_frames 不对 → miss", not map_control.has(csz, 0, 11, map_name="de_inferno"))
        _check("整场缓存命中", map_control.demo_cached(csz, 1, "de_inferno"))
        got = map_control.load(csz, 0, 10, map_name="de_inferno")
        _check("读回位图", got is not None and np.array_equal(got["sv"], res["sv"]))
        # 改地图名 → basis 变了，老缓存立刻失效。
        _check("地图名进 basis", map_control.basis("de_mirage") != b)
        path.unlink()
        _check("删掉回合文件 → 整场不全", not map_control.demo_cached(csz, 1, "de_inferno"))


def main() -> int:
    for fn in (test_state_machine, test_checkpoint_frames, test_geometry_inputs,
               test_cache_roundtrip):
        print(f"\n[{fn.__name__}]")
        fn()
    print("\nmap control unit tests passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
