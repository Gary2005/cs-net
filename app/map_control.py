"""app 侧的图权（``s(v)``）磁盘缓存入口。

算法在 :mod:`scripts.training_data.map_control`；这里只做和 app 有关的部分：

* 每个回合一份 ``<csz>.obs/r<回合 id>.sv.npz``（和遮挡的 r<id>.npz 并排，
  现有删除 csz 的流程会把它们一起清掉）；
* 校验缓存是否还是同一张图、同一套几何 / 算法 / 采样频率；
* 给导入后的后台预处理、以及「一键分析」用的整场循环和进度。

import 这个模块很轻（numpy + 标准库）。算法模块会连带
``scripts.training_data`` 的包级重依赖，所以只在真算的时候才在函数里 import。
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

#: 缓存格式 / 规则版本。改 ``s(v)`` 的定义、FOV 或采样口径就 +1。
CACHE_VERSION = 1

#: 4Hz *检查点*的频率（不是 csz 的采样率）。
RATE_HZ = 4.0

#: 缓存文件名后缀。它和遮挡缓存 `r<id>.npz` 放在同一个 `.obs` 目录。
CACHE_FILE_SUFFIX = ".sv.npz"

_ROOT = Path(__file__).resolve().parents[1]
_TILES_DIR = _ROOT / "maps" / "walkable_tiles"
_MESH_BLOCK_DIR = _ROOT / "maps" / "mesh_block"

#: 进度回调：``progress(0..1, 一句话)``。
Progress = Optional[Callable[[float, str], None]]


def _log(msg: str) -> None:
    print(f"[map-control] {msg}", flush=True)


def cache_dir(csz_path: str | Path) -> Path:
    """和 `.csz` 并排的 `.obs` 目录（同遮挡缓存）。"""
    return Path(csz_path).with_suffix(".obs")


def round_path(csz_path: str | Path, round_id: int) -> Path:
    return cache_dir(csz_path) / f"r{int(round_id):02d}{CACHE_FILE_SUFFIX}"


def _file_key(path: Path) -> str:
    try:
        st = path.stat()
        return f"{path.name}:{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return f"{path.name}:missing"


def basis(map_name: str) -> str:
    """这份缓存是什么规则 / 几何下算出来的。

    地图体素和 mesh_block 都是 ``s(v)`` 的直接输入，所以必须进 key；遮挡缓存
    的 basis 不包含它们，不能直接拿来用。文件只 stat，不读取（状态查询要轻）。
    """
    parts = [
        f"control-v{CACHE_VERSION}",
        f"rate={RATE_HZ}",
        f"map={map_name}",
        f"tiles={_file_key(_TILES_DIR / f'{map_name}.npz')}",
        f"mesh_block={_file_key(_MESH_BLOCK_DIR / f'{map_name}.npz')}",
    ]
    return hashlib.sha1("|".join(parts).encode("utf-8")).hexdigest()[:16]


def _read_meta(path: Path) -> Optional[dict[str, Any]]:
    """只读缓存头部，不把 (K,N) 的 sv 读进来。坏文件当没有缓存。"""
    try:
        with np.load(path, allow_pickle=False) as z:
            return {
                "basis": str(z["basis"].item()),
                "map_name": str(z["map_name"].item()),
                "n_frames": int(z["n_frames"]),
                "round_id": int(z["round_id"]),
            }
    except (OSError, KeyError, ValueError):
        return None


def has(csz_path: str | Path | None, round_id: int, n_frames: int,
        *, map_name: str, basis_value: Optional[str] = None) -> bool:
    """这个回合有可直接使用的图权缓存吗（只读元数据）。"""
    if not csz_path:
        return False
    path = round_path(csz_path, round_id)
    meta = _read_meta(path)
    if meta is None:
        return False
    want = basis_value or basis(map_name)
    return (
        meta["basis"] == want
        and meta["map_name"] == str(map_name)
        and meta["n_frames"] == int(n_frames)
        and meta["round_id"] == int(round_id)
    )


def demo_cached(csz_path: str | Path | None, total_rounds: int,
                map_name: str, *, basis_value: Optional[str] = None) -> bool:
    """整场每个回合都有有效图权缓存吗。

    只做文件头校验（status 页面每次打开都会问，不能为了数文件把整份 sv 都读
    进来）。``total_rounds`` 必须和磁盘上的 ``r*.sv.npz`` 数量一致；某个回合
    缺失 / 损坏 / 版本过期都会让整场算「没分析完」。
    """
    if not csz_path or not map_name or int(total_rounds or 0) <= 0:
        return False
    d = cache_dir(csz_path)
    try:
        files = sorted(d.glob(f"r*{CACHE_FILE_SUFFIX}"))
    except OSError:
        return False
    if len(files) != int(total_rounds):
        return False
    want = basis_value or basis(map_name)
    for p in files:
        meta = _read_meta(p)
        if meta is None:
            return False
        if meta["basis"] != want or meta["map_name"] != str(map_name):
            return False
        if meta["n_frames"] <= 0:
            return False
    return True


def load(csz_path: str | Path | None, round_id: int, n_frames: int,
         *, map_name: str) -> Optional[dict[str, np.ndarray]]:
    """命中就返回完整回合图权数组，否则 ``None``。"""
    if not csz_path or not has(csz_path, round_id, n_frames, map_name=map_name):
        return None
    try:
        with np.load(round_path(csz_path, round_id), allow_pickle=False) as z:
            out = {
                "sv": np.asarray(z["sv"]),
                "sample_frames": np.asarray(z["sample_frames"]),
                "sample_ticks": np.asarray(z["sample_ticks"]),
                "sample_seconds": np.asarray(z["sample_seconds"]),
                "tiles": np.asarray(z["tiles"]),
                "origin_hu": np.asarray(z["origin_hu"], dtype=np.float64).reshape(3).copy(),
                "cell_size_hu": np.asarray(z["cell_size_hu"], dtype=np.float64).reshape(3).copy(),
                "rate_hz": float(z["rate_hz"]),
            }
    except (OSError, KeyError, ValueError):
        return None
    if out["sv"].ndim != 2 or out["sv"].shape[0] != len(out["sample_frames"]):
        return None
    if out["tiles"].ndim != 2 or out["tiles"].shape[1] != 3:
        return None
    if out["sv"].shape[1] != len(out["tiles"]):
        return None
    return out


def _save(csz_path: str | Path, round_id: int, map_name: str, result: dict,
          basis_value: str) -> Optional[Path]:
    """原子写一回合缓存；写不进去只返回 None（不影响已算好的结果）。"""
    path = round_path(csz_path, round_id)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as fh:
            np.savez_compressed(
                fh,
                sv=np.ascontiguousarray(result["sv"], dtype=np.uint16),
                sample_frames=np.ascontiguousarray(result["sample_frames"], dtype=np.int32),
                sample_ticks=np.ascontiguousarray(result["sample_ticks"], dtype=np.int64),
                sample_seconds=np.ascontiguousarray(result["sample_seconds"], dtype=np.float64),
                tiles=np.ascontiguousarray(result["tiles"], dtype=np.int16),
                origin_hu=np.asarray(result["origin_hu"], dtype=np.float64),
                cell_size_hu=np.asarray(result["cell_size_hu"], dtype=np.float64),
                rate_hz=np.asarray(float(result["rate_hz"]), dtype=np.float64),
                n_frames=np.asarray(int(result["n_frames"]), dtype=np.int64),
                round_id=np.asarray(int(round_id), dtype=np.int64),
                map_name=np.asarray(str(map_name)),
                basis=np.asarray(str(basis_value)),
            )
        os.replace(tmp, path)
        return path
    except OSError as exc:
        _log(f"写入缓存失败 {path.name}: {type(exc).__name__}: {exc}")
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return None


def ensure_round(csz_path: str | Path | None, rnd: dict, map_name: str,
                 *, progress: Progress = None) -> dict[str, np.ndarray]:
    """一个回合的图权：命中缓存就读，否则整回合算一遍并写回。"""
    say = progress or (lambda _frac, _msg: None)
    round_id = int(rnd.get("id", 0))
    n_frames = len(rnd.get("ticks") or ())
    if csz_path:
        hit = load(csz_path, round_id, n_frames, map_name=map_name)
        if hit is not None:
            say(1.0, "命中图权缓存")
            return hit

    from scripts.training_data import map_control as core

    result = core.build_round(rnd, map_name, rate_hz=RATE_HZ, progress=progress)
    if csz_path:
        _save(csz_path, round_id, map_name, result, basis(map_name))
    return result


def _cached_round(csz_path: str | Path, rnd: dict, map_name: str) -> bool:
    return has(csz_path, int(rnd.get("id", 0)), len(rnd.get("ticks") or ()),
               map_name=map_name)


def build_demo(csz_path: str | Path, data: dict, *,
               progress: Progress = None) -> dict[str, Any]:
    """整份 demo 的每个回合建一遍图权缓存。

    每回合单独兜异常：一个回合失败不能把导入 / 一键分析整场拖死。调用方可以
    把 ``failed`` 显示出来，或者在下一轮重试。
    """
    map_name = str((data.get("meta") or {}).get("map") or "")
    rounds = data.get("rounds") or []
    say = progress or (lambda _frac, _msg: None)
    built = cached = 0
    failed: list[dict[str, str]] = []
    total = max(1, len(rounds))

    for i, rnd in enumerate(rounds):
        base = i / total
        span = 1.0 / total
        rid = int(rnd.get("id", i))
        say(base, f"缓存图权（回合 {i + 1}/{total}）…")
        try:
            before = _cached_round(csz_path, rnd, map_name)
            ensure_round(
                csz_path, rnd, map_name,
                progress=lambda frac, msg, _b=base, _s=span: say(
                    _b + _s * max(0.0, min(1.0, frac)),
                    f"{msg}（回合 {i + 1}/{total}）",
                ),
            )
            if before:
                cached += 1
            else:
                built += 1
        except Exception as exc:  # noqa: BLE001 - 缺图权不该让导入失败
            failed.append({"round": rid, "error": f"{type(exc).__name__}: {exc}"})

    say(1.0, "图权缓存完成")
    return {
        "map": map_name,
        "rounds": len(rounds),
        "built": built,
        "cached": cached,
        "failed": failed,
    }
